import json

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.dmc import DMControlDataset, load_dmc_slice_train_val  # noqa: E402
from jepa_agent.data.traj_dataset import TrajSubset  # noqa: E402
from jepa_agent.envs.dmc.spec import get_task_spec  # noqa: E402


def _write_collection(path, env_name="dmc_reacher_hard", episodes=4, steps=6, size=8):
    spec = get_task_spec(env_name)
    path.mkdir()
    (path / "obses").mkdir()
    states = torch.arange(episodes * steps * spec.state_dim, dtype=torch.float64).reshape(
        episodes, steps, spec.state_dim
    )
    actions = torch.linspace(-1, 1, episodes * steps * spec.action_dim).reshape(
        episodes, steps, spec.action_dim
    )
    torch.save(states, path / "states.pth")
    torch.save(actions, path / "actions.pth")
    torch.save(torch.full((episodes,), steps), path / "seq_lengths.pth")
    for episode in range(episodes):
        frames = torch.full((steps, size, size, 3), episode, dtype=torch.uint8)
        torch.save(frames, path / "obses" / f"episode_{episode:06d}.pth")
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "jepa_agent.dmc.v1",
                "env_name": spec.env_name,
                "suite": {"domain": spec.domain, "task": spec.task},
                "state_layout": spec.state_layout,
                "states": {"shape": [spec.state_dim], "dtype": "float64"},
                "goal": spec.goal_contract,
                "frames": {"shape": [size, size, 3]},
                "conventions": {
                    "control_steps_per_frame": 2,
                    "proprio": {"source": "state", "slice": [0, spec.state_dim]},
                    "native_target_visible": spec.native_target_visible,
                },
            }
        )
    )
    return states, actions


def test_dmc_dataset_shapes_and_channels(tmp_path) -> None:
    states, actions = _write_collection(tmp_path / "dmc")
    dset = DMControlDataset(str(tmp_path / "dmc"), normalize_action=False)
    obs, loaded_actions, loaded_states, info = dset[1]
    assert obs["visual"].shape == (6, 3, 8, 8)
    assert obs["visual"].dtype == torch.float32
    assert obs["proprio"].shape == (6, 4)
    assert obs["proprio"].dtype == torch.float32
    assert loaded_states.dtype == torch.float64
    torch.testing.assert_close(loaded_states, states[1])
    torch.testing.assert_close(loaded_actions, actions[1])
    assert info == {}


def test_dmc_loader_builds_disjoint_train_validation_slices(tmp_path) -> None:
    _write_collection(tmp_path / "dmc")
    slicers, trajectories = load_dmc_slice_train_val(
        transform=None,
        data_path=str(tmp_path / "dmc"),
        normalize_action=True,
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    train, valid = trajectories["train"], trajectories["valid"]
    assert isinstance(train, TrajSubset) and isinstance(valid, TrajSubset)
    assert len(train) == len(valid) == 2
    assert set(train.indices).isdisjoint(valid.indices)
    assert len(slicers["train"]) == len(slicers["valid"]) == 8
    obs, action, state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, 8, 8)
    assert obs["proprio"].shape == state.shape == (3, 4)
    assert action.shape == (3, 2)


def test_dmc_dataset_rejects_action_repeat_drift(tmp_path) -> None:
    _write_collection(tmp_path / "dmc")
    with pytest.raises(ValueError, match="action_repeat mismatch"):
        DMControlDataset(str(tmp_path / "dmc"), action_repeat=4)


def test_dmc_dataset_rejects_truncated_replay_master(tmp_path) -> None:
    path = tmp_path / "dmc"
    states, _actions = _write_collection(path)
    torch.save(states.float(), path / "states.pth")

    with pytest.raises(ValueError, match="float64 replay master"):
        DMControlDataset(str(path))


def test_dmc_dataset_keeps_reported_pre_float64_collection_readable(tmp_path, caplog) -> None:
    path = tmp_path / "dmc"
    states, _actions = _write_collection(path)
    torch.save(states.float(), path / "states.pth")
    manifest = json.loads((path / "manifest.json").read_text())
    manifest.pop("states")
    (path / "manifest.json").write_text(json.dumps(manifest))

    dset = DMControlDataset(str(path))

    assert dset.states.dtype == torch.float64
    assert "Pre-float64" in caplog.text


def test_dmc_dataset_treats_success_thresholds_as_informational(tmp_path) -> None:
    path = tmp_path / "dmc"
    _write_collection(path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["goal"]["joint_distance_lt"] = 0.1
    (path / "manifest.json").write_text(json.dumps(manifest))

    DMControlDataset(str(path))


@pytest.mark.parametrize(
    ("env_name", "state_dim", "action_dim"),
    [
        ("dmc_reacher_hard", 4, 2),
        ("dmc_cartpole_swingup", 4, 1),
        ("dmc_ball_in_cup_catch", 8, 2),
    ],
)
def test_dmc_dataset_uses_task_dimensions(tmp_path, env_name, state_dim, action_dim) -> None:
    _write_collection(tmp_path / "dmc", env_name=env_name)
    dset = DMControlDataset(str(tmp_path / "dmc"), env_name=env_name)
    obs, actions, states, _info = dset[0]
    assert obs["proprio"].shape == (6, state_dim)
    assert states.shape == (6, state_dim)
    assert actions.shape == (6, action_dim)


def test_dmc_dataset_rejects_wrong_task(tmp_path) -> None:
    _write_collection(tmp_path / "dmc", env_name="dmc_cartpole_swingup")
    with pytest.raises(ValueError, match="expected 'dmc_reacher_hard'"):
        DMControlDataset(str(tmp_path / "dmc"), env_name="dmc_reacher_hard")

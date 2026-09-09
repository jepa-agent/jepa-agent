import json

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.dmc import DMControlDataset, load_dmc_slice_train_val  # noqa: E402
from jepa_agent.data.traj_dataset import TrajSubset  # noqa: E402


def _write_collection(path, episodes=4, steps=6, size=8):
    path.mkdir()
    (path / "obses").mkdir()
    states = torch.arange(episodes * steps * 4, dtype=torch.float32).reshape(episodes, steps, 4)
    actions = torch.linspace(-1, 1, episodes * steps * 2).reshape(episodes, steps, 2)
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
                "env_name": "dmc_reacher_hard",
                "suite": {"domain": "reacher", "task": "hard"},
                "goal": {
                    "type": "visual_state",
                    "criterion": "wrapped_joint_and_fingertip",
                    "joint_distance_lt": 0.2,
                    "fingertip_distance_lt": 0.05,
                    "velocities_affect_success": False,
                },
                "frames": {"shape": [size, size, 3]},
                "conventions": {
                    "control_steps_per_frame": 2,
                    "native_target_visible": False,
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

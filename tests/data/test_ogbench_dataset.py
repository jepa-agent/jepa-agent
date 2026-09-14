"""OGBenchDataset over synthetic collections: the mmbench2-padded point mazes and the
real-width cube with its 19-dim proprio."""

import json

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.ogbench import (  # noqa: E402
    OGBenchDataset,
    load_ogbench_slice_train_val,
)
from jepa_agent.envs.ogbench.state import TASKS  # noqa: E402

E, T, H = 6, 8, 16
MAZE, CUBE = "ogbench_point_maze", "ogbench_cube_single"


def write_collection(root, env_name, *, padded, proprio_dims_real=None):
    """A collection at the task's widths (``padded``: mmbench2's 128/16 on disk)."""
    spec = TASKS[env_name]
    torch.manual_seed(0)
    s_disk, a_disk = (128, 16) if padded else (spec.state_dim, spec.action_dim)
    states = torch.zeros(E, T, s_disk)
    states[:, :, : spec.state_dim] = torch.randn(E, T, spec.state_dim)
    actions = torch.zeros(E, T, a_disk)
    actions[:, :, : spec.action_dim] = torch.randn(E, T, spec.action_dim)
    proprio = torch.randn(E, T, spec.proprio_dim)
    proprio[:, :, 0] = 3.0  # a constant dim exercises the std guard
    torch.save(states, root / "states.pth")
    torch.save(actions, root / "actions.pth")
    torch.save(proprio, root / "proprio.pth")
    torch.save(torch.full((E,), T, dtype=torch.int64), root / "seq_lengths.pth")
    (root / "obses").mkdir()
    for i in range(E):
        frames = torch.randint(0, 255, (T, H, H, 3), dtype=torch.uint8)
        torch.save(frames, root / "obses" / f"episode_{i:03d}.pth")
    conventions = {
        "action": "outgoing",
        "action_dims_on_disk": a_disk,
        "action_dims_real": spec.action_dim,
        "state_dims_on_disk": s_disk,
        "state_dims_real": spec.state_dim,
    }
    if proprio_dims_real is not None:
        conventions["proprio_dims_real"] = proprio_dims_real
    manifest = {
        "env_name": env_name,
        "conventions": conventions,
        "episode_index_map": [
            {"split": "expert", "n_episodes": 4, "global_range": [0, 3]},
            {"split": "val-expert", "n_episodes": 2, "global_range": [4, 5]},
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return states, proprio


def test_point_maze_pads_are_sliced(tmp_path):
    states, _ = write_collection(tmp_path, MAZE, padded=True)
    dset = OGBenchDataset(MAZE, str(tmp_path))
    assert (dset.state_dim, dset.action_dim, dset.proprio_dim) == (9, 2, 1)
    obs, act, state, info = dset[0]
    assert obs["visual"].shape == (T, 3, H, H) and obs["proprio"].shape == (T, 1)
    assert act.shape == (T, 2) and state.shape == (T, 9) and info == {}
    assert torch.equal(state, states[0, :, :9])  # states stay raw: the env restores from them


def test_cube_loads_real_proprio_normalized(tmp_path):
    _, proprio = write_collection(tmp_path, CUBE, padded=False, proprio_dims_real=19)
    dset = OGBenchDataset(CUBE, str(tmp_path))
    assert (dset.state_dim, dset.action_dim, dset.proprio_dim) == (41, 5, 19)
    assert dset.proprio_std[0] == 1.0 and dset.proprio_mean[0] == 3.0  # constant dim: guarded
    obs, _, _, _ = dset[0]
    assert obs["proprio"].shape == (T, 19)
    assert torch.allclose(obs["proprio"][:, 0], torch.zeros(T))  # (3 - 3) / 1
    expected = (proprio[0] - dset.proprio_mean) / dset.proprio_std
    assert torch.allclose(obs["proprio"], expected, atol=1e-5)


def test_manifest_proprio_width_mismatch_is_refused(tmp_path):
    write_collection(tmp_path, CUBE, padded=False, proprio_dims_real=1)
    with pytest.raises(ValueError, match="proprio"):
        OGBenchDataset(CUBE, str(tmp_path))


def test_narrow_proprio_file_is_refused(tmp_path):
    write_collection(tmp_path, CUBE, padded=False)
    torch.save(torch.zeros(E, T, 1), tmp_path / "proprio.pth")
    with pytest.raises(ValueError, match="19"):
        OGBenchDataset(CUBE, str(tmp_path))


def test_named_splits_and_slicing(tmp_path):
    write_collection(tmp_path, CUBE, padded=False, proprio_dims_real=19)
    slicers, traj = load_ogbench_slice_train_val(
        transform=None,
        env_name=CUBE,
        data_path=str(tmp_path),
        train_splits=["expert"],
        val_splits=["val-expert"],
        num_hist=2,
        num_pred=1,
        frameskip=2,
    )
    assert len(traj["train"]) == 4 and len(traj["valid"]) == 2
    assert slicers["train"].action_dim == 5 * 2 and slicers["train"].proprio_dim == 19
    obs, act, state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, H, H) and obs["proprio"].shape == (3, 19)
    assert act.shape == (3, 10) and state.shape == (3, 41)

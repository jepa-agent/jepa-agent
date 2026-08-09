import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

import numpy as np  # noqa: E402

from jepa_agent.data.envs.point_maze import (  # noqa: E402
    PointMazeDataset,
    load_point_maze_slice_train_val,
)

N_TRAJ, T_MAX, H = 6, 10, 16
SEQ_LENGTHS = [10, 8, 10, 9, 10, 10]


@pytest.fixture
def dataset_dir(tmp_path):
    g = torch.Generator().manual_seed(0)
    actions = torch.rand(N_TRAJ, T_MAX, 2, generator=g) - 0.5
    states = torch.cumsum(actions, dim=1).repeat(1, 1, 2)  # 4-dim states
    torch.save(states, tmp_path / "states.pth")
    torch.save(actions, tmp_path / "actions.pth")
    torch.save(torch.tensor(SEQ_LENGTHS), tmp_path / "seq_lengths.pth")
    obs_dir = tmp_path / "obses"
    obs_dir.mkdir()
    for i in range(N_TRAJ):
        frames = torch.randint(0, 256, (T_MAX, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, obs_dir / f"episode_{i:03d}.pth")
        for t in range(T_MAX):
            torch.save(frames[t], obs_dir / f"episode_{i:03d}_frame_{t:03d}.pth")
    return tmp_path


def test_dataset_variable_lengths_and_shapes(dataset_dir):
    ds = PointMazeDataset(data_path=str(dataset_dir), normalize_action=False)
    assert len(ds) == N_TRAJ
    assert ds.get_seq_length(1) == 8
    obs, act, state, info = ds[1]
    assert obs["visual"].shape == (8, 3, H, H)  # HWC on disk -> CHW served
    assert obs["visual"].max() <= 1.0
    assert obs["proprio"].shape == (8, 4)
    assert act.shape == (8, 2) and state.shape == (8, 4)
    assert info == {}


def test_stats_exclude_padding(dataset_dir):
    ds = PointMazeDataset(data_path=str(dataset_dir), normalize_action=True)
    # padding steps beyond seq_length must not skew the stats
    valid = torch.vstack([ds.states[i, : SEQ_LENGTHS[i]] for i in range(N_TRAJ)])
    # states were normalized in-place only for proprios; state stats kept raw
    assert torch.allclose(ds.state_mean, valid.mean(dim=0), atol=1e-5)
    assert np.allclose(ds.proprios.reshape(-1, 4).mean(0).abs().max(), 0, atol=0.2)


def test_frame_files_match_episode_tensor(dataset_dir):
    whole = PointMazeDataset(data_path=str(dataset_dir), use_frame_files=False)
    per_frame = PointMazeDataset(data_path=str(dataset_dir), use_frame_files=True)
    a = whole.load_visual_frames(2, [0, 3, 5])
    b = per_frame.load_visual_frames(2, [0, 3, 5])
    assert torch.equal(a, b)


def test_loader_split(dataset_dir):
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    slicers, _traj = load_point_maze_slice_train_val(
        transform=None,
        n_rollout=None,
        data_path=str(dataset_dir),
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    assert set(slicers) == {"train", "valid"}
    obs, act, _state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, H, H)
    assert act.shape == (3, 2)

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
iio = pytest.importorskip("imageio.v3")

from jepa_agent.data.envs.pusht import (  # noqa: E402
    ACTION_MEAN,
    ACTION_STD,
    PushTDataset,
    load_pusht_slice_train_val,
)
from jepa_agent.data.video_io import read_frames  # noqa: E402

N_TRAJ, T, H = 3, 8, 32


def write_episode_video(path, colors):
    """Encode frames of solid colors (values chosen far apart to survive H.264)."""
    frames = np.stack([np.full((H, H, 3), c, dtype=np.uint8) for c in colors])
    iio.imwrite(path, frames, fps=10, codec="libx264", output_params=["-crf", "10"])


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("pusht_data")
    for split in ("train", "val"):
        d = root / split
        (d / "obses").mkdir(parents=True)
        torch.save(torch.randn(N_TRAJ, T, 5), d / "states.pth")
        torch.save(torch.randn(N_TRAJ, T, 2), d / "rel_actions.pth")
        torch.save(torch.randn(N_TRAJ, T, 2), d / "velocities.pth")
        with open(d / "seq_lengths.pkl", "wb") as f:
            pickle.dump([T] * N_TRAJ, f)
        with open(d / "shapes.pkl", "wb") as f:
            pickle.dump(["T", "L", "Z"], f)
        for i in range(N_TRAJ):
            colors = [(20 + 25 * t) for t in range(T)]
            write_episode_video(d / "obses" / f"episode_{i:03d}.mp4", colors)
    return root


def test_read_frames_exact_indices(dataset_dir):
    video = dataset_dir / "train" / "obses" / "episode_000.mp4"
    frames = read_frames(video, [0, 3, 7])
    assert frames.dtype == torch.uint8
    assert frames.shape == (3, H, H, 3)
    # frame t is solid gray 20 + 25t; codec noise stays well under half a step
    for got, t in zip(frames, [0, 3, 7], strict=True):
        assert abs(got.float().mean().item() - (20 + 25 * t)) < 6


def test_pusht_dataset_shapes_and_normalization(dataset_dir):
    ds = PushTDataset(data_path=str(dataset_dir / "train"), with_velocity=True)
    assert len(ds) == N_TRAJ
    assert ds.state_dim == 7  # 5 + 2 velocity dims
    assert ds.proprio_dim == 4
    assert ds.action_dim == 2
    assert torch.equal(ds.action_mean, ACTION_MEAN)
    assert torch.equal(ds.action_std, ACTION_STD)

    obs, _act, state, info = ds.get_frames(1, [0, 4])
    assert obs["visual"].shape == (2, 3, H, H)
    assert obs["visual"].dtype == torch.float32
    assert obs["visual"].max() <= 1.0
    assert obs["proprio"].shape == (2, 4)
    assert state.shape == (2, 7)
    assert info["shape"] == "L"


def test_pusht_dataset_without_velocity(dataset_dir):
    ds = PushTDataset(data_path=str(dataset_dir / "train"), with_velocity=False)
    assert ds.state_dim == 5
    assert ds.proprio_dim == 2


def test_load_pusht_slice_train_val(dataset_dir):
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    datasets, traj_dset = load_pusht_slice_train_val(
        transform=None,
        n_rollout=None,
        data_path=str(dataset_dir),
        num_hist=2,
        num_pred=1,
        frameskip=2,
    )
    assert set(datasets) == {"train", "valid"}
    # windows per traj: T - num_frames*frameskip + 1 = 8 - 6 + 1 = 3
    assert len(datasets["train"]) == N_TRAJ * 3
    obs, act, _state = datasets["train"][0]
    assert obs["visual"].shape == (3, 3, H, H)
    assert act.shape == (3, 4)  # frameskip-concatenated actions
    assert traj_dset["train"].get_seq_length(0) == T


def test_load_pusht_slice_train_val_from_a_hub_path(dataset_dir, monkeypatch):
    """An hf:// root resolves once, before the train/val split joins."""
    import huggingface_hub

    calls = []

    def fake_snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, revision))
        return str(dataset_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    datasets, _traj = load_pusht_slice_train_val(
        transform=None, n_rollout=None, data_path="hf://org/pusht@v1", num_hist=2, num_pred=1
    )
    assert calls == [("org/pusht", "v1")]
    assert len(datasets["train"]) == N_TRAJ * (T - 3 + 1)

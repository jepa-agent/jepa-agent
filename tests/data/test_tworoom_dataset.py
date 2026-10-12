import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from jepa_agent.data.envs.tworoom import TwoRoomDataset, load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.planning.tasks import _plain_params  # noqa: E402

N_TRAJ, T, H = 6, 8, 16


#: layout tensors as saved by the tests and by the released data (N, T, 1), float32
LAYOUT_SHAPES = [(N_TRAJ, T), (N_TRAJ, T, 1)]


@pytest.fixture(params=LAYOUT_SHAPES, ids=["NT", "NT1"])
def dataset_dir(tmp_path, request):
    g = torch.Generator().manual_seed(0)
    actions = torch.rand(N_TRAJ, T, 2, generator=g) - 0.5
    states = torch.cumsum(actions, dim=1) + 30
    torch.save(states, tmp_path / "states.pth")
    torch.save(actions, tmp_path / "actions.pth")
    torch.save(torch.full(request.param, 30.0), tmp_path / "door_locations.pth")
    torch.save(torch.full(request.param, 32.0), tmp_path / "wall_locations.pth")
    obs_dir = tmp_path / "obses"
    obs_dir.mkdir()
    for i in range(N_TRAJ):
        frames = torch.randint(0, 256, (T, 3, H, H), dtype=torch.uint8, generator=g)
        torch.save(frames, obs_dir / f"episode_{i:03d}.pth")
    return tmp_path


def test_dataset_shapes_and_params(dataset_dir):
    ds = TwoRoomDataset(data_path=str(dataset_dir), normalize_action=False)
    assert len(ds) == N_TRAJ
    assert ds.action_dim == 2 and ds.state_dim == 2 and ds.proprio_dim == 2
    assert ds.get_seq_length(0) == T

    obs, act, state, info = ds[1]
    assert obs["visual"].shape == (T, 3, H, H)
    assert obs["visual"].max() <= 1.0  # frames stored uint8, served /255
    assert obs["proprio"].shape == (T, 2)
    assert act.shape == (T, 2) and state.shape == (T, 2)
    # per-trajectory layout: the two-room env's reset params
    assert info["wall_location"].shape == () and info["wall_location"].item() == 32
    assert info["door_location"].shape == () and info["door_location"].item() == 30
    # a task spec stores them as plain numbers, which the env's reset accepts
    plain = _plain_params(info)
    assert plain == {"wall_location": 32, "door_location": 30}
    assert not any(isinstance(v, list) for v in plain.values())


def test_normalization_stats_from_data(dataset_dir):
    ds = TwoRoomDataset(data_path=str(dataset_dir), normalize_action=True)
    assert np.allclose(ds.actions.mean(dim=(0, 1)), 0.0, atol=1e-5)
    assert np.allclose(ds.actions.std(dim=(0, 1)), 1.0, atol=1e-2)
    assert ds.proprio_mean.shape == (2,)


def test_loader_random_split(dataset_dir):
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    slicers, traj = load_tworoom_slice_train_val(
        transform=None,
        n_rollout=None,
        data_path=str(dataset_dir),
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    assert set(slicers) == {"train", "valid"}
    assert len(traj["train"]) + len(traj["valid"]) == N_TRAJ
    obs, act, _state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, H, H)
    assert act.shape == (3, 2)


def test_loader_rejects_unknown_split_mode(dataset_dir):
    with pytest.raises(ValueError, match="split_mode"):
        load_tworoom_slice_train_val(transform=None, data_path=str(dataset_dir), split_mode="nope")


def test_folder_split_from_a_hub_path(dataset_dir, tmp_path_factory, monkeypatch):
    """An hf:// root resolves once, before the train/val split joins."""
    import shutil

    import huggingface_hub

    # dataset_dir is tmp_path itself: copy out of it, never into it
    root = tmp_path_factory.mktemp("hub_copy")
    for split in ("train", "val"):
        shutil.copytree(dataset_dir, root / split)
    calls = []

    def fake_snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, revision))
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    _slicers, traj = load_tworoom_slice_train_val(
        transform=None,
        n_rollout=None,
        data_path="hf://org/wall@v1",
        split_mode="folder",
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    assert calls == [("org/wall", "v1")]
    assert len(traj["train"]) == N_TRAJ and len(traj["valid"]) == N_TRAJ

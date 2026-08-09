import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.traj_dataset import (  # noqa: E402
    TrajDataset,
    TrajSlicerDataset,
    get_train_val_sliced,
    random_split_traj,
    split_traj_datasets,
)


class SyntheticTrajDataset(TrajDataset):
    """In-memory trajectories where every value encodes (traj, t) for easy checks."""

    def __init__(self, n_traj=4, length=10, action_dim=2):
        self.n_traj, self.length = n_traj, length
        self.action_dim = action_dim
        self.proprio_dim = 3
        self.state_dim = 5

    def __len__(self):
        return self.n_traj

    def get_seq_length(self, idx):
        return self.length

    def __getitem__(self, idx):
        t = torch.arange(self.length, dtype=torch.float32)
        obs = {
            "visual": (idx * 100 + t)[:, None, None, None].expand(-1, 3, 4, 4).clone(),
            "proprio": (idx * 100 + t)[:, None].expand(-1, self.proprio_dim).clone(),
        }
        act = (idx * 100 + t)[:, None].expand(-1, self.action_dim).clone()
        state = (idx * 100 + t)[:, None].expand(-1, self.state_dim).clone()
        return obs, act, state, {}


def make_slicer(num_frames=4, frameskip=1, **kwargs):
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    return TrajSlicerDataset(SyntheticTrajDataset(**kwargs), num_frames, frameskip)


def test_slice_count_and_dims():
    ds = make_slicer(num_frames=4, frameskip=1)
    # per trajectory: length - num_frames * frameskip + 1 = 7 windows
    assert len(ds) == 4 * 7
    assert ds.action_dim == 2  # frameskip 1: no concat growth
    assert ds.proprio_dim == 3
    assert ds.state_dim == 5


def test_slices_are_permuted_but_deterministic_under_seed():
    a = make_slicer().slices
    b = make_slicer().slices
    assert np.array_equal(a, b)  # same global seed -> same permutation
    ordered = sorted(map(tuple, a))
    assert not np.array_equal(a, np.array(ordered))  # actually shuffled


def test_getitem_window_contents():
    ds = make_slicer(num_frames=4, frameskip=1)
    i, start, end = ds.slices[0]
    obs, act, state = ds[0]
    expected = i * 100 + torch.arange(start, end, dtype=torch.float32)
    assert torch.equal(state[:, 0], expected)
    assert torch.equal(obs["proprio"][:, 0], expected)
    assert act.shape == (4, 2)


def test_frameskip_slices_obs_but_concats_actions():
    ds = make_slicer(num_frames=3, frameskip=2, length=12)
    i, start, end = ds.slices[0]
    assert end - start == 6  # num_frames * frameskip
    _obs, act, state = ds[0]
    assert state.shape[0] == 3  # obs/state subsampled by frameskip
    assert act.shape == (3, 4)  # actions concatenated per model step
    expected = i * 100 + torch.arange(start, end, 2, dtype=torch.float32)
    assert torch.equal(state[:, 0], expected)
    # each model step carries both raw actions of its window
    both_actions = torch.tensor([i * 100 + start] * 2 + [i * 100 + start + 1] * 2)
    assert torch.equal(act[0], both_actions.float())


def test_short_sequences_are_skipped():
    ds = make_slicer(num_frames=11, frameskip=1, length=10)
    assert len(ds) == 0


def test_split_and_subset_passthrough():
    base = SyntheticTrajDataset(n_traj=10)
    train, val = split_traj_datasets(base, train_fraction=0.8, random_seed=1)
    assert len(train) == 8 and len(val) == 2
    assert train.proprio_dim == 3  # attribute passthrough
    assert train.get_seq_length(0) == 10

    parts = random_split_traj(base, [7, 3], generator=torch.Generator().manual_seed(0))
    assert [len(p) for p in parts] == [7, 3]
    with pytest.raises(ValueError, match="Sum of input lengths"):
        random_split_traj(base, [5, 3])


def test_get_train_val_sliced():
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    _train, _val, train_slices, val_slices = get_train_val_sliced(
        SyntheticTrajDataset(n_traj=10), train_fraction=0.8, num_frames=4
    )
    assert len(train_slices) == 8 * 7
    assert len(val_slices) == 2 * 7

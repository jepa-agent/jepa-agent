import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.traj_dataset import (  # noqa: E402
    EPISODE_STORAGE,
    TrajDataset,
    TrajSlicerDataset,
    get_train_val_sliced,
    random_split_traj,
    read_episode_window,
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


@pytest.mark.parametrize(("stride", "starts"), [(5, [0, 5, 10]), (2, [0, 2, 4, 6, 8, 10])])
def test_window_stride_keeps_every_kth_start(stride, starts):
    ds = TrajSlicerDataset(SyntheticTrajDataset(n_traj=2, length=30), 4, 5, window_stride=stride)
    assert sorted(map(tuple, ds.slices.tolist())) == [
        (traj, start, start + 20) for traj in range(2) for start in starts
    ]
    index = next(i for i, entry in enumerate(ds.slices) if tuple(entry) == (1, 10, 30))
    obs, act, state = ds[index]
    expected = torch.tensor([110, 115, 120, 125], dtype=torch.float32)
    assert torch.equal(state[:, 0], expected)
    assert torch.equal(obs["proprio"][:, 0], expected)
    assert torch.equal(obs["visual"][:, 0, 0, 0], expected)
    assert torch.equal(act, torch.arange(110, 130).float().repeat_interleave(2).reshape(4, 10))


@pytest.mark.parametrize("stride", [0, -1, True, False, 1.5, "2", None])
def test_window_stride_rejects_invalid_values(stride):
    with pytest.raises(ValueError, match="window_stride"):
        TrajSlicerDataset(SyntheticTrajDataset(), 4, 1, window_stride=stride)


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


def test_short_sequence_guard_accounts_for_frameskip(caplog):
    # length 10 < num_frames * frameskip = 20: zero windows. The old guard
    # compared against bare num_frames, admitting these episodes silently.
    import logging

    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.traj_dataset"):
        ds = make_slicer(num_frames=4, frameskip=5, length=10)
    assert len(ds) == 0
    assert any("num_frames*frameskip" in rec.message for rec in caplog.records)
    # an all-short dataset raises the loud empty-dataset alarm
    assert any(rec.levelno == logging.ERROR for rec in caplog.records)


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


class FastPathTrajDataset(SyntheticTrajDataset):
    """Adds the ``get_frames`` capability so slicers take the fast path —
    the path that reads the dataset by ATTRIBUTE access, which TrajSubset
    forwards to its parent unmapped."""

    def get_frames(self, idx, frames):
        obs, act, state, info = self[idx]
        frames = list(frames)
        return (
            {key: val[frames] for key, val in obs.items()},
            act[frames],
            state[frames],
            info,
        )


class VisualFramesTrajDataset(SyntheticTrajDataset):
    """Adds ``load_visual_frames`` plus the tensor storage (``proprios``,
    ``states``, ``actions``) the fastest slicer path reads by attribute — the
    layout of the PushT / ManiSkill / collection loaders."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        items = [self[i] for i in range(len(self))]
        self._visual = torch.stack([o["visual"] for o, _, _, _ in items])
        self.proprios = torch.stack([o["proprio"] for o, _, _, _ in items])
        self.actions = torch.stack([a for _, a, _, _ in items])
        self.states = torch.stack([s for _, _, s, _ in items])

    def load_visual_frames(self, episode_idx, frame_indices):
        return self._visual[episode_idx, list(frame_indices)]


def test_subset_refuses_per_episode_storage():
    # Guardrail: a split hands out dataset-level metadata but never storage
    # that is indexed by episode — by attribute it would use the parent's numbering.
    train, _val = split_traj_datasets(VisualFramesTrajDataset(n_traj=6), 0.5, random_seed=1)
    assert train.proprio_dim == 3 and train.action_dim == 2
    for name in EPISODE_STORAGE:
        with pytest.raises(AttributeError, match="per-episode storage"):
            getattr(train, name)


@pytest.mark.parametrize(
    "dataset_cls", [SyntheticTrajDataset, FastPathTrajDataset, VisualFramesTrajDataset]
)
def test_read_episode_window_maps_split_indices_on_every_path(dataset_cls):
    # item access / get_frames / load_visual_frames must all agree with the
    # parent read at the mapped index, incl. a non-contiguous trailing (goal) frame
    base = dataset_cls(n_traj=6, length=10)
    train, _val = split_traj_datasets(base, 0.5, random_seed=3)
    frames, (a0, a1) = [1, 3, 5, 8], (1, 5)
    for k in range(len(train)):
        obs, act, state = read_episode_window(train, k, frames, (a0, a1))
        ref_obs, ref_act, ref_state, _ = base[int(train.indices[k])]
        for key in ref_obs:
            assert torch.equal(obs[key], ref_obs[key][frames])
        assert torch.equal(act, ref_act[a0:a1])
        assert torch.equal(state, ref_state[frames])


@pytest.mark.parametrize("dataset_cls", [FastPathTrajDataset, VisualFramesTrajDataset])
def test_subset_slicer_reads_its_own_episodes(dataset_cls):
    # Regression: with a random split, each slicer must read only the parent
    # episodes belonging to ITS subset — the fast paths used to read parent
    # episodes 0..len(subset)-1, overlapping train and val.
    np.random.seed(0)  # noqa: NPY002 -- slicer permutation reads the global RNG
    dset = dataset_cls(n_traj=10, length=10)
    train, val = split_traj_datasets(dset, train_fraction=0.5, random_seed=42)
    for subset in (train, val):
        allowed = {int(i) for i in subset.indices}
        slicer = TrajSlicerDataset(subset, num_frames=2, frameskip=1)
        seen = set()
        for k in range(len(slicer)):
            obs, _act, _state = slicer[k]
            seen.add(int(obs["proprio"][0, 0].item()) // 100)  # value encodes traj id
        assert seen == allowed
    assert set(map(int, train.indices)).isdisjoint(map(int, val.indices))


def test_get_train_val_sliced():
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    _train, _val, train_slices, val_slices = get_train_val_sliced(
        SyntheticTrajDataset(n_traj=10), train_fraction=0.8, num_frames=4
    )
    assert len(train_slices) == 8 * 7
    assert len(val_slices) == 2 * 7

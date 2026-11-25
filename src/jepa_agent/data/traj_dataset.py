"""Trajectory datasets and the sliding-window slicer used for training."""

import abc
import logging
from collections.abc import Sequence, Sized
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch import default_generator, randperm
from torch.utils.data import Dataset, Subset

log = logging.getLogger(__name__)


class TrajDataset(Dataset, Sized, abc.ABC):
    """A dataset of whole trajectories; makes no assumption about storage format.
    ``dset[i]`` is ``(obs, actions, states, params)`` and ``len(dset)`` the
    trajectory count."""

    @abc.abstractmethod
    def get_seq_length(self, idx: int) -> int:
        """Length of the idx-th trajectory."""
        raise NotImplementedError


#: Per-episode storage a split must never hand out by attribute: indexed on a
#: subset it would use the PARENT's episode numbering. Read episodes through
#: :func:`read_episode_window` (or item access), which maps split indices.
EPISODE_STORAGE = frozenset(
    {
        "states",
        "actions",
        "proprios",
        "load_raw_frames",
        "load_visual_frames",
        "load_visual_obs",
        "get_frames",
    }
)


class TrajSubset(TrajDataset, Subset):
    """Subset of a trajectory dataset at specified indices. Item access and
    ``get_seq_length`` map through ``indices``; dataset-level attributes (dims,
    normalization stats, manifest, transform) pass through to the parent.
    Per-episode storage (:data:`EPISODE_STORAGE`) does not: reached by
    attribute it would be indexed in the parent's numbering."""

    def __init__(self, dataset: TrajDataset, indices: Sequence[int]) -> None:
        Subset.__init__(self, dataset, indices)

    def get_seq_length(self, idx: int) -> int:
        return self.dataset.get_seq_length(self.indices[idx])  # type: ignore[attr-defined]

    def __getattr__(self, name: str):
        if name in EPISODE_STORAGE:
            raise AttributeError(
                f"TrajSubset does not forward per-episode storage {name!r}: indexed by "
                "attribute it would use the parent's episode numbering. Read episodes with "
                "read_episode_window() or item access."
            )
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


def resolve_episode(dataset: TrajDataset, episode: int) -> tuple[TrajDataset, int]:
    """The parent dataset and its index for ``episode`` of ``dataset``, through
    any nesting of :class:`TrajSubset`."""
    while isinstance(dataset, TrajSubset):
        episode = int(dataset.indices[episode])
        dataset = dataset.dataset  # type: ignore[assignment]
    return dataset, int(episode)


def read_episode_window(
    dataset: TrajDataset,
    episode: int,
    frame_idx: Sequence[int],
    action_range: tuple[int, int],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """``(obs at frame_idx, actions[start:end], states at frame_idx)`` of one
    episode — the one place slicers read trajectory storage.

    Resolves split indices first, then takes the dataset's fastest path:
    ``load_visual_obs`` (frames under ``visual``, frozen features under ``frozen_features``,
    or both) or
    ``load_visual_frames`` + tensor storage, else ``get_frames`` over the
    covering range, else item access. ``frame_idx`` may be non-contiguous
    (a hindsight goal frame appended to a window); ``action_range`` is
    ``[start, end)`` in env steps.
    """
    ds: Any
    ds, i = resolve_episode(dataset, episode)  # capability dispatch below is structural
    frames = [int(f) for f in frame_idx]
    a0, a1 = int(action_range[0]), int(action_range[1])
    if hasattr(ds, "load_visual_obs"):
        obs = {**ds.load_visual_obs(i, frames), "proprio": ds.proprios[i, frames]}
        return obs, ds.actions[i, a0:a1], ds.states[i, frames]
    if hasattr(ds, "load_visual_frames"):
        obs = {"visual": ds.load_visual_frames(i, frames), "proprio": ds.proprios[i, frames]}
        return obs, ds.actions[i, a0:a1], ds.states[i, frames]
    if hasattr(ds, "get_frames"):
        lo, hi = min(*frames, a0), max(*frames, a1 - 1) + 1
        obs, act, state, _ = ds.get_frames(i, range(lo, hi))
        rel = [f - lo for f in frames]
        return {k: v[rel] for k, v in obs.items()}, act[a0 - lo : a1 - lo], state[rel]
    obs, act, state, _ = ds[i]
    return {k: v[frames] for k, v in obs.items()}, act[a0:a1], state[frames]


class TrajSlicerDataset(TrajDataset):
    """All (traj, start, end) windows of ``num_frames`` model steps.

    The windows are permuted once at construction using the GLOBAL numpy RNG —
    this is why DataLoaders use ``shuffle=False`` and why ``seed_everything``
    must run before dataset construction (load-bearing for reproducibility).
    """

    def __init__(
        self,
        dataset: TrajDataset,
        num_frames: int,
        frameskip: int = 1,
        process_actions: str = "concat",
        window_stride: int = 1,
    ) -> None:
        """``window_stride`` keeps every k-th window start (raw steps). With
        ``window_stride == frameskip`` windows start only at frames ``0, k, 2k, ...``,
        so every window frame is one the agent observed in a collection whose
        stored frames are raw env steps. The DMC and collection loaders (OGBench,
        ManiSkill, Meta-World, Isaac Lab rope) take ``window_stride``; the PushT,
        PointMaze (top-down and first-person) and TwoRoom loaders do not, so setting
        it there fails at build."""
        if (
            isinstance(window_stride, bool)
            or not isinstance(window_stride, int)
            or window_stride < 1
        ):
            raise ValueError(f"window_stride must be an integer >= 1, got {window_stride}")
        self.dataset = dataset
        self.num_frames = num_frames
        self.frameskip = frameskip
        slices: list[tuple[int, int, int]] = []
        for i in range(len(self.dataset)):
            T = self.dataset.get_seq_length(i)
            # A window spans num_frames * frameskip raw steps; guarding on bare
            # num_frames let shorter episodes pass and contribute zero windows.
            if T - num_frames * frameskip < 0:
                log.warning(
                    "Ignored short sequence #%d: len=%d < num_frames*frameskip=%d",
                    i,
                    T,
                    num_frames * frameskip,
                )
            else:
                slices += [
                    (i, start, start + num_frames * self.frameskip)
                    for start in range(0, T - num_frames * frameskip + 1, window_stride)
                ]  # slice indices follow convention [start, end)
        if not slices:
            log.error(
                "TrajSlicerDataset is EMPTY: no episode of the %d given reaches "
                "num_frames*frameskip=%d steps. Training on this dataset would run "
                "zero iterations yet still save checkpoints.",
                len(self.dataset),
                num_frames * frameskip,
            )
        self.slices = np.random.permutation(slices)  # noqa: NPY002 -- see docstring

        self.proprio_dim: int = self.dataset.proprio_dim  # type: ignore[attr-defined]
        if process_actions == "concat":
            self.action_dim: int = self.dataset.action_dim * self.frameskip  # type: ignore[attr-defined]
        else:
            self.action_dim = self.dataset.action_dim  # type: ignore[attr-defined]

        self.state_dim: int = self.dataset.state_dim  # type: ignore[attr-defined]

    def get_seq_length(self, idx: int) -> int:
        return self.num_frames

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        i, start, end = self.slices[idx]
        obs, act, state = read_episode_window(
            self.dataset, i, range(start, end, self.frameskip), (start, end)
        )
        act = rearrange(act, "(n f) d -> n (f d)", n=self.num_frames)  # concat actions
        return (obs, act, state)


def random_split_traj(
    dataset: TrajDataset,
    lengths: Sequence[int],
    generator: torch.Generator | None = default_generator,
) -> list[TrajSubset]:
    if sum(lengths) != len(dataset):
        raise ValueError("Sum of input lengths does not equal the length of the input dataset!")

    indices = randperm(sum(lengths), generator=generator).tolist()
    return [
        TrajSubset(dataset, indices[offset - length : offset])
        for offset, length in zip(accumulate(lengths), lengths, strict=True)
    ]


def split_traj_datasets(
    dataset: TrajDataset, train_fraction: float = 0.95, random_seed: int = 42
) -> tuple[TrajSubset, TrajSubset]:
    dataset_length = len(dataset)
    lengths = [
        int(train_fraction * dataset_length),
        dataset_length - int(train_fraction * dataset_length),
    ]
    train_set, val_set = random_split_traj(
        dataset, lengths, generator=torch.Generator().manual_seed(random_seed)
    )
    return train_set, val_set


def get_train_val_sliced(
    traj_dataset: TrajDataset,
    train_fraction: float = 0.9,
    random_seed: int = 42,
    num_frames: int = 10,
    frameskip: int = 1,
) -> tuple[TrajSubset, TrajSubset, TrajSlicerDataset, TrajSlicerDataset]:
    train, val = split_traj_datasets(
        traj_dataset, train_fraction=train_fraction, random_seed=random_seed
    )
    train_slices = TrajSlicerDataset(train, num_frames, frameskip)
    val_slices = TrajSlicerDataset(val, num_frames, frameskip)
    return train, val, train_slices, val_slices

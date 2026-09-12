"""Trajectory datasets and the sliding-window slicer used for training."""

import abc
import logging
from collections.abc import Sequence
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch import default_generator, randperm
from torch.utils.data import Dataset, Subset

log = logging.getLogger(__name__)


class TrajDataset(Dataset, abc.ABC):
    """A dataset of whole trajectories; makes no assumption about storage format."""

    @abc.abstractmethod
    def __len__(self) -> int:
        """Number of trajectories."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_seq_length(self, idx: int) -> int:
        """Length of the idx-th trajectory."""
        raise NotImplementedError


class TrajSubset(TrajDataset, Subset):
    """Subset of a trajectory dataset at specified indices, with attribute
    passthrough to the underlying dataset."""

    def __init__(self, dataset: TrajDataset, indices: Sequence[int]) -> None:
        Subset.__init__(self, dataset, indices)

    def __len__(self) -> int:
        return len(self.indices)

    def get_seq_length(self, idx: int) -> int:
        return self.dataset.get_seq_length(self.indices[idx])  # type: ignore[attr-defined]

    def __getattr__(self, name: str):
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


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
    ) -> None:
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
                    for start in range(T - num_frames * frameskip + 1)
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
        ds: Any = self.dataset  # capability dispatch below is structural, not typed
        # The fast paths below reach the dataset through ATTRIBUTE access, which
        # TrajSubset forwards to its parent unmapped (only item access maps
        # through Subset.__getitem__) — so resolve split indices once here and
        # read the parent directly. Without this, train/val slicers over a
        # random split both read parent episodes 0..len(subset)-1: overlapping
        # splits with window bounds from a different episode.
        while isinstance(ds, TrajSubset):
            i = ds.indices[i]
            ds = ds.dataset
        if hasattr(ds, "load_visual_frames"):
            frame_idx = list(range(start, end, self.frameskip))
            visual = ds.load_visual_frames(i, frame_idx)
            proprio = ds.proprios[i, frame_idx]
            obs = {"visual": visual, "proprio": proprio}
            state = ds.states[i, frame_idx]
            act = ds.actions[i, start:end]
        elif hasattr(ds, "get_frames"):
            obs, act, state, _ = ds.get_frames(i, range(start, end))
            for k, v in obs.items():
                obs[k] = v[:: self.frameskip]
            state = state[:: self.frameskip]
        else:
            obs, act, state, _ = ds[i]
            for k, v in obs.items():
                obs[k] = v[start : end : self.frameskip]
            state = state[start : end : self.frameskip]
            act = act[start:end]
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

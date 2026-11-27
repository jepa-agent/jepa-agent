"""Point-maze trajectory dataset over a LeRobot v3.0 collection.

The collection root holds a ``train/`` and a ``val/`` dataset, read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader`: states, actions, lengths
(valid rows) and frames all come from the v3 tables and video files.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from jepa_agent.data.lerobot import LeRobotV3Reader, split_root
from jepa_agent.data.stats import by_kind, check_stats_source, reduce_action_stats, resolve_stats
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.data.visual_obs import VisualObs
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)


class PointMazeDataset(VisualObs, TrajDataset):
    states: torch.Tensor
    actions: torch.Tensor
    proprios: torch.Tensor
    seq_lengths: Any  # tensor of valid row counts
    n_rollout: int | None
    _lerobot_source_episodes: list[int] | None

    def __init__(
        self,
        data_path: str | Path = "data/point_maze",
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = False,
        action_scale: float = 1.0,
        frame_cache: bool = False,
        frozen_features: str | None = None,
    ) -> None:
        self.data_path = resolve_data_path(data_path)
        self.transform = transform
        self.action_scale = action_scale
        self._load(n_rollout)
        self.attach_caches(frame_cache=frame_cache, frozen_features=frozen_features)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        if normalize_action:
            self.set_normalization_stats(
                action=self.get_data_mean_std(self.actions, self.seq_lengths),
                state=self.get_data_mean_std(self.states, self.seq_lengths),
                proprio=self.get_data_mean_std(self.proprios, self.seq_lengths),
            )
        else:
            self.action_mean = torch.zeros(self.action_dim)
            self.action_std = torch.ones(self.action_dim)
            self.state_mean = torch.zeros(self.state_dim)
            self.state_std = torch.ones(self.state_dim)
            self.proprio_mean = torch.zeros(self.proprio_dim)
            self.proprio_std = torch.ones(self.proprio_dim)
            self.actions = (self.actions - self.action_mean) / self.action_std
            self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    def _load(self, n_rollout: int | None) -> None:
        """This folder is one complete dataset (one split). ``n_rollout`` keeps
        the first n episodes of the split."""
        reader = LeRobotV3Reader(self.data_path)
        self.n_rollout = n_rollout
        n = self.n_rollout or reader.num_episodes
        episodes = list(range(reader.num_episodes))[:n]
        self.readers = [reader]
        sources = reader.episode_field("source_episode")
        # per loaded episode, its index in the source dataset; None when the
        # sidecar records none (a v3.0 dataset not written by our converter)
        self._lerobot_source_episodes = (
            [sources[e] for e in episodes] if len(sources) == reader.num_episodes else None
        )
        # float32 whatever the stored dtype (a float64 source stays float64 on disk)
        self.states = reader.column("observation.state")[episodes].float()
        self.actions = reader.column("action")[episodes] / self.action_scale
        # the valid row count is the episode length; padded rows never enter
        # slicing, get_all_actions or the normalization statistics
        valid_counts = reader.valid_counts
        self.seq_lengths = torch.tensor([valid_counts[e] for e in episodes])
        self.proprios = self.states.clone()
        log.info("Loaded %d rollouts from %s", len(episodes), self.data_path)

    def set_normalization_stats(
        self,
        *,
        action: tuple[torch.Tensor, torch.Tensor],
        state: tuple[torch.Tensor, torch.Tensor],
        proprio: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Adopt precomputed ``(mean, std)`` per kind and normalize with them.

        The slice factory passes the training split's statistics (or a
        checkpoint's) to both splits. Constructed directly on one split folder,
        a dataset normalizes with that split's own statistics.
        """
        self.action_mean, self.action_std = action
        self.state_mean, self.state_std = state
        self.proprio_mean, self.proprio_std = proprio
        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    @staticmethod
    def get_data_mean_std(
        data: torch.Tensor, traj_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stats over valid (non-padding) steps only."""
        all_data = []
        for traj in range(len(traj_lengths)):
            traj_len = traj_lengths[traj]
            all_data.append(data[traj, :traj_len])
        stacked = torch.vstack(all_data)
        return torch.mean(stacked, dim=0), torch.std(stacked, dim=0)

    def get_seq_length(self, idx: int) -> int:
        return self.seq_lengths[idx]

    def get_all_actions(self) -> torch.Tensor:
        result = []
        for i in range(len(self.seq_lengths)):
            T = self.seq_lengths[i]
            result.append(self.actions[i, :T, :])
        return torch.cat(result, dim=0)

    def get_frames(self, idx: int, frames):
        proprio = self.proprios[idx, frames]
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        obs = {**self.load_visual_obs(idx, frames), "proprio": proprio}
        return obs, act, state, {}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)


def load_point_maze_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/point_maze",
    normalize_action: bool = False,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    stats_from: str = "train",
    norm_stats: Mapping[str, Any] | None = None,
    frame_cache: bool = False,
    frozen_features: str | None = None,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """Build train/val slicer datasets from the collection's ``train/`` and ``val/``.
    ``frame_cache`` reads each split's frame cache instead of its video, ``frozen_features`` its
    feature cache of that name (:mod:`jepa_agent.data.feature_cache`).

    ``n_rollout`` keeps the first n episodes of each split. With
    ``normalize_action``, both splits normalize with one set of statistics over
    the train split (``stats_from="train"``) or over both splits together
    (``"train_val"``, the statistics of the whole collection). A checkpoint's
    ``norm_stats`` are adopted instead (:mod:`jepa_agent.data.stats`). Packed
    action statistics reduce to this collection's action width only when every
    packed move has identical statistics; otherwise the loader raises ValueError.
    """
    check_stats_source(stats_from)
    root = split_root(data_path)  # once, so an hf:// root resolves before the split joins
    dset_train, dset_val = (
        PointMazeDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / split,
            frame_cache=frame_cache,
            frozen_features=frozen_features,
        )
        for split in ("train", "val")
    )
    if normalize_action or norm_stats is not None:
        sides = (dset_train,) if stats_from == "train" else (dset_train, dset_val)
        computed = None
        if normalize_action:
            computed = {
                f"{kind}_{which}": value
                for kind, (mean, std) in _combined_stats(sides).items()
                for which, value in (("mean", mean), ("std", std))
            }
        provided = (
            reduce_action_stats(norm_stats, dset_train.action_dim)
            if norm_stats is not None
            else None
        )
        stats = by_kind(resolve_stats(computed, provided, "point_maze"))
        dset_train.set_normalization_stats(**stats)
        dset_val.set_normalization_stats(**stats)
    datasets = {
        "train": TrajSlicerDataset(dset_train, num_hist + num_pred, frameskip),
        "valid": TrajSlicerDataset(dset_val, num_hist + num_pred, frameskip),
    }
    traj_dset: dict[str, TrajDataset] = {"train": dset_train, "valid": dset_val}
    return datasets, traj_dset


def _combined_stats(
    dsets: Sequence[PointMazeDataset],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """(mean, std) of action/state/proprio over the valid rows of the given splits.

    The episodes are merged in source episode order, so the float reduction
    runs in the order of the whole source dataset and the values are the
    source's statistics to the last ulp. A split folder whose sidecar records
    no source episodes keeps folder order, after every episode that has one.
    """
    entries: list[tuple[tuple[bool, int, int, int], PointMazeDataset, int]] = []
    for split, dset in enumerate(dsets):
        sources = dset._lerobot_source_episodes
        for i in range(len(dset)):
            source = sources[i] if sources is not None else 0
            entries.append(((sources is None, source, split, i), dset, i))
    entries.sort(key=lambda entry: entry[0])

    lengths = torch.tensor([int(dset.seq_lengths[i]) for _, dset, i in entries])
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, attr in (("action", "actions"), ("state", "states"), ("proprio", "proprios")):
        # the episodes as one padded tensor, so get_data_mean_std stacks exactly
        # their valid rows
        blocks = [getattr(dset, attr)[i] for _, dset, i in entries]
        padded = torch.zeros(len(blocks), max(b.shape[0] for b in blocks), blocks[0].shape[-1])
        for row, block in zip(padded, blocks, strict=True):
            row[: block.shape[0]] = block
        stats[name] = PointMazeDataset.get_data_mean_std(padded, lengths)
    return stats

"""Two-room (wall) trajectory dataset over a LeRobot v3.0 collection.

The collection root holds a ``train/`` and a ``val/`` dataset, read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader`: the door and wall layout
arrive as the ``layout.door``/``layout.wall`` columns and the frames decode from
the packed lossless video.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from jepa_agent.data.lerobot import LeRobotV3Reader, split_root
from jepa_agent.data.stats import by_kind, check_stats_source, resolve_stats
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.data.visual_obs import VisualObs
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)


class TwoRoomDataset(VisualObs, TrajDataset):
    states: torch.Tensor
    actions: torch.Tensor
    proprios: torch.Tensor
    door_locations: torch.Tensor
    wall_locations: torch.Tensor
    n_rollout: int | None
    _lerobot_source_episodes: list[int] | None

    def __init__(
        self,
        data_path: str | Path = "data/wall_single",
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
        self.n_rollout = n_rollout
        log.info("Loading two-room dataset from %s ...", self.data_path)
        self._load()
        self.attach_caches(frame_cache=frame_cache, frozen_features=frozen_features)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]
        self.traj_len = self.actions.shape[1]
        if normalize_action:
            self.set_normalization_stats(
                action=(self.actions.mean(dim=(0, 1)), self.actions.std(dim=(0, 1))),
                state=(self.states.mean(dim=(0, 1)), self.states.std(dim=(0, 1))),
                proprio=(self.proprios.mean(dim=(0, 1)), self.proprios.std(dim=(0, 1))),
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

    def _load(self) -> None:
        """This folder is one complete dataset (one split). ``n_rollout`` keeps
        the first n episodes of the split."""
        reader = LeRobotV3Reader(self.data_path)
        n = self.n_rollout or reader.num_episodes
        episodes = list(range(reader.num_episodes))[:n]
        self.readers = [reader]
        sources = reader.episode_field("source_episode")
        # per loaded episode, its index in the source dataset; None when the
        # sidecar records none (a v3.0 dataset not written by our converter)
        self._lerobot_source_episodes = (
            [sources[e] for e in episodes] if len(sources) == reader.num_episodes else None
        )

        states = reader.column("observation.state")[episodes]
        actions = reader.column("action")[episodes] / self.action_scale
        door = reader.column("layout.door")[episodes]
        wall = reader.column("layout.wall")[episodes]
        # rows past the last recorded state/action are padding (valid=False):
        # trim to the valid count
        valid_counts = reader.valid_counts
        traj_len = min(valid_counts[e] for e in episodes)
        if any(valid_counts[e] != traj_len for e in episodes):
            log.warning("episodes carry different valid row counts; trimming all to %d", traj_len)
        # contiguous: strided views would change the reduction order of the
        # normalization statistics by 1 ulp against the source dataset
        self.states = states[:, :traj_len].contiguous()
        self.proprios = self.states.clone()
        self.actions = actions[:, :traj_len].contiguous()
        self.door_locations = door[:, :traj_len].contiguous()
        self.wall_locations = wall[:, :traj_len].contiguous()
        log.info("Loaded %d rollouts", len(episodes))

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

    def get_seq_length(self, idx: int) -> int:
        return self.traj_len

    def get_all_actions(self) -> torch.Tensor:
        result = []
        for i in range(len(self.states)):
            T = self.get_seq_length(i)
            result.append(self.actions[i, :T, :])
        return torch.cat(result, dim=0)

    def get_frames(self, idx: int, frames):
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        proprio = self.proprios[idx, frames]
        door_location = self.door_locations[idx, frames]
        wall_location = self.wall_locations[idx, frames]
        obs = {**self.load_visual_obs(idx, frames), "proprio": proprio}
        return (
            obs,
            act,
            state,
            # 0-d: the released data stores the layout as (N, T, 1)
            {
                "door_location": door_location[0].reshape(()),
                "wall_location": wall_location[0].reshape(()),
            },
        )

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.states)  # min(n_rollout, available), like point_maze/pusht


def load_tworoom_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/wall_single",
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

    ``n_rollout`` keeps the first n episodes of each split. With
    ``normalize_action``, both splits normalize with one set of statistics over
    the train split (``stats_from="train"``) or over both splits together
    (``"train_val"``, the statistics of the whole collection). A checkpoint's
    ``norm_stats`` are adopted instead (:mod:`jepa_agent.data.stats`).
    ``frame_cache`` reads each split's frame cache instead of its video,
    ``frozen_features`` its feature cache of that name instead of frames
    (:mod:`jepa_agent.data.feature_cache`).
    """
    check_stats_source(stats_from)
    root = split_root(data_path)  # once, so an hf:// root resolves before the split joins
    dset_train, dset_val = (
        TwoRoomDataset(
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
        stats = by_kind(resolve_stats(computed, norm_stats, "tworoom"))
        dset_train.set_normalization_stats(**stats)
        dset_val.set_normalization_stats(**stats)
    datasets = {
        "train": TrajSlicerDataset(dset_train, num_hist + num_pred, frameskip),
        "valid": TrajSlicerDataset(dset_val, num_hist + num_pred, frameskip),
    }
    traj_dset: dict[str, TrajDataset] = {"train": dset_train, "valid": dset_val}
    return datasets, traj_dset


def _combined_stats(
    dsets: Sequence[TwoRoomDataset],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """(mean, std) of action/state/proprio over the rows of the given splits.

    The episodes are stacked in source episode order, so the float sum runs in
    the order of the whole source dataset and the values equal its
    ``mean/std(dim=(0, 1))`` bitwise. A split folder whose sidecar records no
    source episodes keeps folder order, after every episode that has one.
    """
    entries: list[tuple[tuple[bool, int, int, int], TwoRoomDataset, int]] = []
    for split, dset in enumerate(dsets):
        sources = dset._lerobot_source_episodes
        for i in range(len(dset)):
            source = sources[i] if sources is not None else 0
            entries.append(((sources is None, source, split, i), dset, i))
    entries.sort(key=lambda entry: entry[0])

    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, attr in (("action", "actions"), ("state", "states"), ("proprio", "proprios")):
        # vstacked episode rows reduce exactly like mean/std over the dims
        # (0, 1) of the whole dataset's (N, T, D) tensor
        data = torch.vstack([getattr(dset, attr)[i] for _, dset, i in entries])
        stats[name] = (data.mean(dim=0), data.std(dim=0))
    return stats

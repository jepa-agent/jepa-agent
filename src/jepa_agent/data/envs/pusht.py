"""PushT/PushObj trajectory dataset over a LeRobot v3.0 collection.

The collection root holds one dataset per split (``train/``, ``val/``, and for
PushObj its held-out shape subsets), read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader`.

Normalization statistics come from the train split (``stats_from="train"``,
:mod:`jepa_agent.data.stats`); the module-level constants are the DINO-WM
statistics checkpoints from before that convention trained under
(``stats_from="constants"``), and the fallback of the stats-only stub goal
preparation from pre-sampled segments builds when the checkpoint carries none.
"""

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from einops import rearrange

from jepa_agent.data.collection import mean_std_guarded
from jepa_agent.data.lerobot import LeRobotV3Reader, split_root
from jepa_agent.data.stats import (
    STATS_KINDS,
    STATS_SOURCES,
    as_tensors,
    by_kind,
    check_stats_source,
    identity_stats,
    resolve_stats,
)
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)

# the DINO-WM statistics (stats_from="constants"): what checkpoints from before the
# train-split convention normalized with
ACTION_MEAN = torch.tensor([-0.0087, 0.0068])
ACTION_STD = torch.tensor([0.2019, 0.2002])
STATE_MEAN = torch.tensor([236.6155, 264.5674, 255.1307, 266.3721, 1.9584, -2.93032027, 2.54307914])
STATE_STD = torch.tensor([101.1202, 87.0112, 52.7054, 57.4971, 1.7556, 74.84556075, 74.14009094])
PROPRIO_MEAN = torch.tensor([236.6155, 264.5674, -2.93032027, 2.54307914])
PROPRIO_STD = torch.tensor([101.1202, 87.0112, 74.84556075, 74.14009094])


class PushTDataset(TrajDataset):
    states: torch.Tensor
    actions: torch.Tensor
    proprios: torch.Tensor
    velocities: torch.Tensor
    seq_lengths: list[int]
    shapes: list[str]
    n_rollout: int | None
    _lerobot: LeRobotV3Reader

    def __init__(
        self,
        n_rollout: int | None = None,
        transform: Callable | None = None,
        data_path: str | Path = "data/pusht_dataset",
        normalize_action: bool = True,
        relative: bool = True,
        action_scale: float = 100.0,
        with_velocity: bool = True,  # agent's velocity
    ) -> None:
        self.data_path = resolve_data_path(data_path)
        self.transform = transform
        self.relative = relative
        self.normalize_action = normalize_action
        self.action_scale = action_scale
        self.with_velocity = with_velocity
        self._load(n_rollout)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        if normalize_action:
            stats = {
                f"{kind}_{which}": value
                for kind, attr in STATS_KINDS
                for which, value in zip(
                    ("mean", "std"), self.get_data_mean_std(getattr(self, attr)), strict=True
                )
            }
        else:
            stats = identity_stats(self.action_dim, self.state_dim, self.proprio_dim)
        self.set_normalization_stats(**by_kind(stats))

    def _load(self, n_rollout: int | None) -> None:
        """This folder is one complete dataset (one split). ``n_rollout`` keeps
        the first n episodes of the split."""
        reader = LeRobotV3Reader(self.data_path)
        self.n_rollout = n_rollout
        n = self.n_rollout if self.n_rollout else reader.num_episodes
        episodes = list(range(reader.num_episodes))[:n]
        self._lerobot = reader

        states = reader.column("observation.state")[episodes].float()
        action_column = "action" if self.relative else "action.absolute"
        self.actions = reader.column(action_column)[episodes] / self.action_scale
        # the valid row count is the episode length; padded rows never enter
        # slicing, get_all_actions or the normalization statistics
        valid_counts = reader.valid_counts
        self.seq_lengths = [valid_counts[e] for e in episodes]
        shapes = reader.episode_field("shape")
        self.shapes = (
            shapes[:n]
            if len(shapes) == reader.num_episodes and None not in shapes
            else ["T"] * len(episodes)
        )
        # for pusht, the first 2 dims of state are the agent position (proprio)
        self.proprios = states[..., :2].clone()
        if self.with_velocity:
            self.velocities = reader.column("observation.velocity")[episodes].float()
            states = torch.cat([states, self.velocities], dim=-1)
            self.proprios = torch.cat([self.proprios, self.velocities], dim=-1)
        self.states = states
        log.info("Loaded %d rollouts from %s", len(episodes), self.data_path)

    def set_normalization_stats(
        self,
        *,
        action: tuple[torch.Tensor, torch.Tensor],
        state: tuple[torch.Tensor, torch.Tensor],
        proprio: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Adopt ``(mean, std)`` per kind and normalize actions and proprio with
        them; states stay raw. The split factory calls it on splits built without
        normalization (their identity statistics leave the values exact)."""
        self.action_mean, self.action_std = action
        self.state_mean, self.state_std = state
        self.proprio_mean, self.proprio_std = proprio
        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    def valid_rows(self, values: torch.Tensor) -> torch.Tensor:
        """The unpadded rows of every episode, in order, as ``(N, D)``."""
        return torch.cat([values[i, :T] for i, T in enumerate(self.seq_lengths)])

    def get_data_mean_std(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-dim mean and std over the valid (non-padding) rows of every episode;
        a constant column gets std 1 so it normalizes to zero."""
        return mean_std_guarded(self.valid_rows(data))

    def get_seq_length(self, idx: int) -> int:
        return self.seq_lengths[idx]

    def get_all_actions(self) -> torch.Tensor:
        result = []
        for i in range(len(self.seq_lengths)):
            T = self.seq_lengths[i]
            result.append(self.actions[i, :T, :])
        return torch.cat(result, dim=0)

    def load_visual_frames(self, episode_idx: int, frame_indices) -> torch.Tensor:
        """Decode only the requested frames (the slicer's frameskip-subsampled
        indices) — decoding the full window and discarding 4/5 of it starves
        the GPU during training."""
        image = self._lerobot.frames(episode_idx, frame_indices)  # (T, H, W, C) uint8
        image = image / 255.0
        image = rearrange(image, "T H W C -> T C H W")
        if self.transform:
            image = self.transform(image)
        return image

    def get_frames(self, idx: int, frames):
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        proprio = self.proprios[idx, frames]
        shape = self.shapes[idx]
        image = self.load_visual_frames(idx, frames)
        obs = {"visual": image, "proprio": proprio}
        return obs, act, state, {"shape": shape}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)


def constant_stats(state_dim: int, proprio_dim: int) -> dict[str, torch.Tensor]:
    """The DINO-WM constants at the dataset's widths (``with_velocity`` drops two)."""
    return {
        "action_mean": ACTION_MEAN,
        "action_std": ACTION_STD,
        "state_mean": STATE_MEAN[:state_dim],
        "state_std": STATE_STD[:state_dim],
        "proprio_mean": PROPRIO_MEAN[:proprio_dim],
        "proprio_std": PROPRIO_STD[:proprio_dim],
    }


def load_pusht_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/pusht_dataset",
    normalize_action: bool = True,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    with_velocity: bool = True,
    stats_from: str = "train",
    norm_stats: Mapping[str, Any] | None = None,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, PushTDataset]]:
    """Build train/val slicer datasets from the ``<data_path>/{train,val}`` split
    datasets. ``n_rollout`` keeps the first n episodes of each split. With
    ``normalize_action`` both splits normalize with the statistics of the train
    split's valid rows (``stats_from="train"``), of both splits (``"train_val"``)
    or the DINO-WM constants (``"constants"``, what earlier checkpoints trained
    under). A checkpoint's ``norm_stats`` are adopted instead
    (:mod:`jepa_agent.data.stats`)."""
    check_stats_source(stats_from, (*STATS_SOURCES, "constants"))
    root = split_root(data_path)  # once, so an hf:// root resolves before the split joins
    train_dset, val_dset = (
        PushTDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / folder,
            normalize_action=False,
            with_velocity=with_velocity,
        )
        for folder in ("train", "val")
    )
    if normalize_action or norm_stats is not None:
        computed = None
        if normalize_action and stats_from == "constants":
            computed = constant_stats(train_dset.state_dim, train_dset.proprio_dim)
        elif normalize_action:
            sides = (train_dset,) if stats_from == "train" else (train_dset, val_dset)
            computed = {}
            for kind, attr in STATS_KINDS:
                rows = torch.cat([d.valid_rows(getattr(d, attr)) for d in sides])
                computed[f"{kind}_mean"], computed[f"{kind}_std"] = mean_std_guarded(rows)
        stats = by_kind(resolve_stats(computed, norm_stats, "pusht"))
        train_dset.set_normalization_stats(**stats)
        val_dset.set_normalization_stats(**stats)

    num_frames = num_hist + num_pred
    datasets = {
        "train": TrajSlicerDataset(train_dset, num_frames, frameskip),
        "valid": TrajSlicerDataset(val_dset, num_frames, frameskip),
    }
    traj_dset = {"train": train_dset, "valid": val_dset}
    return datasets, traj_dset


def make_pusht_stats_stub(
    transform: Any, norm_stats: Mapping[str, Any] | None = None
) -> SimpleNamespace:
    """Stats-only stand-in for a PushT dataset, for evaluations that need no
    training data (the ``segments`` task source carries states+actions itself):
    the checkpoint's ``norm_stats`` when it carries them, else the DINO-WM
    constants at the paper's widths (5 state, 4 proprio)."""
    stats = as_tensors(norm_stats) if norm_stats is not None else constant_stats(5, 4)
    return SimpleNamespace(
        action_dim=int(stats["action_mean"].shape[-1]), transform=transform, **stats
    )

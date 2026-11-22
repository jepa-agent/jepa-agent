"""PushT/PushObj trajectory dataset over a LeRobot v3.0 collection.

The collection root holds one dataset per split (``train/``, ``val/``, and for
PushObj its held-out shape subsets), read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader`.

The module-level normalization statistics are public API: goal preparation from
pre-sampled segments builds a stats-only preprocessor from them without loading
the full dataset.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from einops import rearrange

from jepa_agent.data.latent_cache import CachedVisualObs, attach_caches
from jepa_agent.data.lerobot import LeRobotV3Reader, split_root
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)

# precomputed dataset stats
ACTION_MEAN = torch.tensor([-0.0087, 0.0068])
ACTION_STD = torch.tensor([0.2019, 0.2002])
STATE_MEAN = torch.tensor([236.6155, 264.5674, 255.1307, 266.3721, 1.9584, -2.93032027, 2.54307914])
STATE_STD = torch.tensor([101.1202, 87.0112, 52.7054, 57.4971, 1.7556, 74.84556075, 74.14009094])
PROPRIO_MEAN = torch.tensor([236.6155, 264.5674, -2.93032027, 2.54307914])
PROPRIO_STD = torch.tensor([101.1202, 87.0112, 74.84556075, 74.14009094])


class PushTDataset(CachedVisualObs, TrajDataset):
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
        frame_cache: bool = False,
        latents: str | None = None,
    ) -> None:
        self.data_path = resolve_data_path(data_path)
        self.transform = transform
        self.relative = relative
        self.normalize_action = normalize_action
        self.action_scale = action_scale
        self.with_velocity = with_velocity
        self._load(n_rollout)
        attach_caches(self.readers, frame_cache=frame_cache, latents=latents)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        if normalize_action:
            self.action_mean = ACTION_MEAN
            self.action_std = ACTION_STD
            self.state_mean = STATE_MEAN[: self.state_dim]
            self.state_std = STATE_STD[: self.state_dim]
            self.proprio_mean = PROPRIO_MEAN[: self.proprio_dim]
            self.proprio_std = PROPRIO_STD[: self.proprio_dim]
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

    @property
    def readers(self) -> list[LeRobotV3Reader]:
        return [self._lerobot]

    def _reader_episode(self, idx: int) -> tuple[LeRobotV3Reader, int]:
        return self._lerobot, idx

    def get_frames(self, idx: int, frames):
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        proprio = self.proprios[idx, frames]
        shape = self.shapes[idx]
        obs = {**self.load_visual_obs(idx, frames), "proprio": proprio}
        return obs, act, state, {"shape": shape}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)


def load_pusht_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/pusht_dataset",
    normalize_action: bool = True,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    with_velocity: bool = True,
    frame_cache: bool = False,
    latents: str | None = None,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, PushTDataset]]:
    """Build train/val slicer datasets from the ``<data_path>/{train,val}`` split
    datasets. ``n_rollout`` keeps the first n episodes of each split; ``frame_cache``
    reads each split's frame cache instead of its video, ``latents`` its latent cache of
    that name instead of frames (:mod:`jepa_agent.data.latent_cache`)."""
    root = split_root(data_path)  # once, so an hf:// root resolves before the split joins
    train_dset = PushTDataset(
        n_rollout=n_rollout,
        transform=transform,
        data_path=root / "train",
        normalize_action=normalize_action,
        with_velocity=with_velocity,
        frame_cache=frame_cache,
        latents=latents,
    )
    val_dset = PushTDataset(
        n_rollout=n_rollout,
        transform=transform,
        data_path=root / "val",
        normalize_action=normalize_action,
        with_velocity=with_velocity,
        frame_cache=frame_cache,
        latents=latents,
    )

    num_frames = num_hist + num_pred
    datasets = {
        "train": TrajSlicerDataset(train_dset, num_frames, frameskip),
        "valid": TrajSlicerDataset(val_dset, num_frames, frameskip),
    }
    traj_dset = {"train": train_dset, "valid": val_dset}
    return datasets, traj_dset


def make_pusht_stats_stub(transform: Any) -> SimpleNamespace:
    """Stats-only stand-in for a PushT dataset, for evaluations that need no
    training data (the ``segments`` task source carries states+actions itself)."""
    return SimpleNamespace(
        action_dim=2,
        action_mean=ACTION_MEAN,
        action_std=ACTION_STD,
        state_mean=STATE_MEAN[:5],
        state_std=STATE_STD[:5],
        proprio_mean=PROPRIO_MEAN[:4],
        proprio_std=PROPRIO_STD[:4],
        transform=transform,
    )

"""PushT/PushObj trajectory dataset: tensor states/actions + per-episode mp4s.

The module-level normalization statistics are public API: goal preparation from
pre-sampled segments builds a stats-only preprocessor from them without loading
the full dataset.
"""

import logging
import pickle
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.data.video_io import read_frames
from jepa_agent.hub import resolve_data_path

if TYPE_CHECKING:
    from jepa_agent.data.lerobot import LeRobotV3Reader

log = logging.getLogger(__name__)

# precomputed dataset stats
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
    _lerobot_episodes: list[int]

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
        self._lerobot: LeRobotV3Reader | None = None
        if (self.data_path / "meta" / "info.json").is_file():
            self._load_lerobot(n_rollout)
        else:
            self._load_legacy(n_rollout)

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

    def _load_legacy(self, n_rollout: int | None) -> None:
        self.states = torch.load(self.data_path / "states.pth", weights_only=True).float()
        actions_file = "rel_actions.pth" if self.relative else "abs_actions.pth"
        self.actions = torch.load(self.data_path / actions_file, weights_only=True).float()
        self.actions = self.actions / self.action_scale  # scaled back up in env

        with open(self.data_path / "seq_lengths.pkl", "rb") as f:
            self.seq_lengths = pickle.load(f)

        # per-episode block shapes; assume all "T" if the file is absent
        shapes_file = self.data_path / "shapes.pkl"
        if shapes_file.exists():
            with open(shapes_file, "rb") as f:
                self.shapes = pickle.load(f)
        else:
            self.shapes = ["T"] * len(self.states)

        self.n_rollout = n_rollout
        n = self.n_rollout if self.n_rollout else len(self.states)

        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.seq_lengths = self.seq_lengths[:n]
        # for pusht, the first 2 dims of state are the agent position (proprio)
        self.proprios = self.states[..., :2].clone()
        if self.with_velocity:
            velocities = torch.load(self.data_path / "velocities.pth", weights_only=True)
            self.velocities = velocities[:n].float()
            self.states = torch.cat([self.states, self.velocities], dim=-1)
            self.proprios = torch.cat([self.proprios, self.velocities], dim=-1)
        log.info("Loaded %d rollouts from %s", n, self.data_path)

    def _load_lerobot(self, n_rollout: int | None) -> None:
        """The LeRobot v3.0 layout: this folder is one complete dataset (one
        split). ``n_rollout`` keeps the first n episodes of the split."""
        from jepa_agent.data.lerobot import LeRobotV3Reader

        reader = LeRobotV3Reader(self.data_path)
        self.n_rollout = n_rollout
        n = self.n_rollout if self.n_rollout else reader.num_episodes
        episodes = list(range(reader.num_episodes))[:n]
        self._lerobot = reader
        self._lerobot_episodes = episodes

        states = reader.column("observation.state")[episodes]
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
            self.velocities = reader.column("observation.velocity")[episodes]
            states = torch.cat([states, self.velocities], dim=-1)
            self.proprios = torch.cat([self.proprios, self.velocities], dim=-1)
        self.states = states
        log.info("Loaded %d rollouts from %s (LeRobot v3.0)", n, self.data_path)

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
        if self._lerobot is not None:
            image = self._lerobot.frames(self._lerobot_episodes[episode_idx], frame_indices)
        else:
            video = self.data_path / "obses" / f"episode_{episode_idx:03d}.mp4"
            image = read_frames(video, list(frame_indices))  # (T, H, W, C) uint8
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


def load_pusht_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/pusht_dataset",
    normalize_action: bool = True,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    with_velocity: bool = True,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, PushTDataset]]:
    """Build train/val slicer datasets from the ``<data_path>/{train,val}`` split.

    A LeRobot v3.0 root carries the {train,val} folders as one complete dataset
    per split, so each ``PushTDataset`` dispatches per folder and the split is
    never recomputed. Passing one split folder itself is refused (its parent is
    the root). ``n_rollout`` keeps the first n episodes of each split.
    """
    root = resolve_data_path(data_path)  # once, so an hf:// root resolves before the split joins
    if (root / "meta" / "info.json").is_file():
        raise ValueError(
            f"{root} is itself one LeRobot v3.0 dataset (a single split); pass its parent "
            f"{root.parent} (the folder holding the train/ and val/ datasets) instead"
        )
    train_dset = PushTDataset(
        n_rollout=n_rollout,
        transform=transform,
        data_path=root / "train",
        normalize_action=normalize_action,
        with_velocity=with_velocity,
    )
    val_dset = PushTDataset(
        n_rollout=n_rollout,
        transform=transform,
        data_path=root / "val",
        normalize_action=normalize_action,
        with_velocity=with_velocity,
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

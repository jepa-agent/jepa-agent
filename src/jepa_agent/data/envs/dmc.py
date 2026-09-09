"""Trajectory loader for the in-repo DM Control collection format.

Layout::

    manifest.json
    states.pth          # (E, T, 4), qpos || qvel
    actions.pth         # (E, T, 2), outgoing actions
    seq_lengths.pth     # (E,)
    obses/episode_000000.pth  # (T, H, W, 3), uint8
"""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset, get_train_val_sliced
from jepa_agent.envs.dmc.spec import (
    ACTION_DIM,
    DOMAIN,
    ENV_NAME,
    FINGERTIP_SUCCESS_DIST,
    JOINT_SUCCESS_DIST,
    STATE_DIM,
    TASK,
)

log = logging.getLogger(__name__)

FORMAT = "jepa_agent.dmc.v1"


class DMControlDataset(TrajDataset):
    """Random-policy DM Control episodes collected by ``scripts/collect_dmc.py``."""

    def __init__(
        self,
        data_path: str,
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = False,
        action_repeat: int = 2,
    ) -> None:
        self.data_path = Path(data_path)
        self.transform = transform
        manifest_path = self.data_path / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"Missing DM Control collection manifest: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError(
                f"Unsupported DM Control collection format {self.manifest.get('format')!r}; "
                f"expected {FORMAT!r}"
            )
        if self.manifest.get("env_name") != ENV_NAME:
            raise ValueError(
                f"Collection is for {self.manifest.get('env_name')!r}, expected {ENV_NAME!r}"
            )
        suite = self.manifest.get("suite", {})
        if suite != {"domain": DOMAIN, "task": TASK}:
            raise ValueError(f"Collection has incompatible DM Control task identity: {suite!r}")
        conventions = self.manifest.get("conventions", {})
        if conventions.get("control_steps_per_frame") != action_repeat:
            raise ValueError(
                "Collection action_repeat mismatch: manifest has "
                f"{conventions.get('control_steps_per_frame')!r}, expected {action_repeat}"
            )
        if conventions.get("native_target_visible") is not False:
            raise ValueError("Collection must use hidden native reacher targets")
        goal = self.manifest.get("goal", {})
        expected_goal = {
            "type": "visual_state",
            "criterion": "wrapped_joint_and_fingertip",
            "joint_distance_lt": JOINT_SUCCESS_DIST,
            "fingertip_distance_lt": FINGERTIP_SUCCESS_DIST,
            "velocities_affect_success": False,
        }
        if goal != expected_goal:
            raise ValueError(f"Collection has incompatible goal contract: {goal!r}")

        states = torch.load(self.data_path / "states.pth", map_location="cpu", weights_only=True)
        actions = torch.load(self.data_path / "actions.pth", map_location="cpu", weights_only=True)
        seq_lengths = torch.load(
            self.data_path / "seq_lengths.pth", map_location="cpu", weights_only=True
        )
        if states.ndim != 3 or states.shape[-1] != STATE_DIM:
            raise ValueError(f"states must have shape (E, T, {STATE_DIM}), got {states.shape}")
        if actions.ndim != 3 or actions.shape[-1] != ACTION_DIM:
            raise ValueError(f"actions must have shape (E, T, {ACTION_DIM}), got {actions.shape}")
        if states.shape[:2] != actions.shape[:2]:
            raise ValueError(
                f"states/actions leading shapes differ: {states.shape[:2]} vs {actions.shape[:2]}"
            )
        if seq_lengths.shape != (states.shape[0],):
            raise ValueError(
                f"seq_lengths must have shape ({states.shape[0]},), got {seq_lengths.shape}"
            )
        if torch.any(seq_lengths < 1) or torch.any(seq_lengths > states.shape[1]):
            raise ValueError("seq_lengths contains an out-of-range episode length")

        n = len(states) if n_rollout is None else min(int(n_rollout), len(states))
        self.states = states[:n].float()
        self.actions = actions[:n].float()
        self.seq_lengths = seq_lengths[:n].long()
        self.proprios = self.states.clone()
        self.action_dim = ACTION_DIM
        self.state_dim = STATE_DIM
        self.proprio_dim = STATE_DIM
        log.info("Loaded %d DM Control reacher episodes from %s", n, self.data_path)

        if normalize_action:
            self.action_mean, self.action_std = self._mean_std(self.actions)
            self.state_mean, self.state_std = self._mean_std(self.states)
            self.proprio_mean, self.proprio_std = self._mean_std(self.proprios)
        else:
            self.action_mean = torch.zeros(self.action_dim)
            self.action_std = torch.ones(self.action_dim)
            self.state_mean = torch.zeros(self.state_dim)
            self.state_std = torch.ones(self.state_dim)
            self.proprio_mean = torch.zeros(self.proprio_dim)
            self.proprio_std = torch.ones(self.proprio_dim)

        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    def _mean_std(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = torch.cat(
            [values[i, : int(length)] for i, length in enumerate(self.seq_lengths)], dim=0
        )
        mean, std = valid.mean(dim=0), valid.std(dim=0)
        if torch.any(std == 0):
            raise ValueError("Cannot normalize a DM Control collection with a constant column")
        return mean, std

    def __len__(self) -> int:
        return len(self.seq_lengths)

    def get_seq_length(self, idx: int) -> int:
        return int(self.seq_lengths[idx])

    def get_all_actions(self) -> torch.Tensor:
        return torch.cat(
            [self.actions[i, : self.get_seq_length(i)] for i in range(len(self))], dim=0
        )

    def _episode_frames(self, idx: int) -> torch.Tensor:
        path = self.data_path / "obses" / f"episode_{idx:06d}.pth"
        if not path.exists():
            raise ValueError(f"Missing visual episode: {path}")
        frames = torch.load(path, map_location="cpu", weights_only=True)
        expected = (self.get_seq_length(idx), *self.manifest["frames"]["shape"])
        if tuple(frames.shape) != expected:
            raise ValueError(f"{path} has shape {tuple(frames.shape)}, expected {expected}")
        if frames.dtype != torch.uint8:
            raise ValueError(f"{path} must contain uint8 frames, got {frames.dtype}")
        return frames

    def load_visual_frames(self, episode_idx: int, frame_indices: Sequence[int]) -> torch.Tensor:
        frame_indices = list(frame_indices)
        raw = self._episode_frames(episode_idx)[frame_indices]
        visual = rearrange(raw.float() / 255.0, "t h w c -> t c h w")
        return self.transform(visual) if self.transform else visual

    def get_frames(self, idx: int, frames: Sequence[int]):
        frame_indices = list(frames)
        obs = {
            "visual": self.load_visual_frames(idx, frame_indices),
            "proprio": self.proprios[idx, frame_indices],
        }
        return (
            obs,
            self.actions[idx, frame_indices],
            self.states[idx, frame_indices],
            {},
        )

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))


def load_dmc_slice_train_val(
    transform: Callable | None,
    data_path: str = "data/dmc/reacher_hard",
    n_rollout: int | None = None,
    normalize_action: bool = True,
    action_repeat: int = 2,
    split_ratio: float = 0.9,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    dset = DMControlDataset(
        data_path=data_path,
        n_rollout=n_rollout,
        transform=transform,
        normalize_action=normalize_action,
        action_repeat=action_repeat,
    )
    train, valid, train_slices, valid_slices = get_train_val_sliced(
        traj_dataset=dset,
        train_fraction=split_ratio,
        num_frames=num_hist + num_pred,
        frameskip=frameskip,
    )
    return {"train": train_slices, "valid": valid_slices}, {"train": train, "valid": valid}

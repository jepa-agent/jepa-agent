"""Point-maze trajectory dataset: tensors on disk with variable-length episodes.

Layout: ``states.pth``, ``actions.pth``, ``seq_lengths.pth`` plus per-episode
frame tensors — either one ``obses/episode_XXX.pth`` per episode or (with
``use_frame_files``) one ``obses/episode_XXX_frame_YYY.pth`` per frame.
"""

import logging
from collections.abc import Callable

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    get_train_val_sliced,
)
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)


class PointMazeDataset(TrajDataset):
    def __init__(
        self,
        data_path: str = "data/point_maze",
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = False,
        action_scale: float = 1.0,
        use_preprocessed: bool = False,
        use_frame_files: bool = False,
    ) -> None:
        self.data_path = resolve_data_path(data_path)
        self.transform = transform
        self.use_preprocessed = use_preprocessed
        self.use_frame_files = use_frame_files

        self.states = torch.load(self.data_path / "states.pth", weights_only=True).float()
        self.actions = torch.load(self.data_path / "actions.pth", weights_only=True).float()
        self.actions = self.actions / action_scale  # scaled back up in env
        self.seq_lengths = torch.load(self.data_path / "seq_lengths.pth", weights_only=True)

        self.n_rollout = n_rollout
        n = self.n_rollout or len(self.states)
        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.seq_lengths = self.seq_lengths[:n]
        self.proprios = self.states.clone()
        log.info("Loaded %d rollouts", n)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        if normalize_action:
            self.action_mean, self.action_std = self.get_data_mean_std(
                self.actions, self.seq_lengths
            )
            self.state_mean, self.state_std = self.get_data_mean_std(self.states, self.seq_lengths)
            self.proprio_mean, self.proprio_std = self.get_data_mean_std(
                self.proprios, self.seq_lengths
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
        visual = self.load_visual_frames(idx, frames)
        proprio = self.proprios[idx, frames]
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        obs = {"visual": visual, "proprio": proprio}
        return obs, act, state, {}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)

    def load_visual_frames(self, episode_idx: int, frame_indices):
        """Load only the requested visual frames for one episode."""
        frame_indices = list(frame_indices)
        if self.use_frame_files:
            raw_visual = self._load_frames_from_frame_files(episode_idx, frame_indices)
        else:
            episode_visual = self._load_episode_visual_tensor(episode_idx)
            raw_visual = episode_visual[frame_indices]

        if self.use_preprocessed:
            return raw_visual

        visual = raw_visual / 255.0
        visual = rearrange(visual, "T H W C -> T C H W")
        if self.transform:
            visual = self.transform(visual)
        return visual

    def _load_episode_visual_tensor(self, idx: int) -> torch.Tensor:
        image_path = self.data_path / "obses" / f"episode_{idx:03d}.pth"
        if not image_path.exists():
            raise ValueError(f"Failed to load image for episode {idx}")
        return torch.load(image_path, map_location="cpu", weights_only=True)

    def _load_frames_from_frame_files(self, episode_idx: int, frame_indices) -> torch.Tensor:
        frames = []
        frame_dir = self.data_path / "obses"
        for frame_idx in frame_indices:
            frame_path = frame_dir / f"episode_{episode_idx:03d}_frame_{frame_idx:03d}.pth"
            if not frame_path.exists():
                raise ValueError(f"Failed to load frame {frame_idx} for episode {episode_idx}")
            frames.append(torch.load(frame_path, map_location="cpu", weights_only=True))
        return torch.stack(frames, dim=0)


def load_point_maze_slice_train_val(
    transform: Callable | None,
    n_rollout: int | None = 50,
    data_path: str = "data/point_maze",
    normalize_action: bool = False,
    split_ratio: float = 0.8,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    use_preprocessed: bool = False,
    use_frame_files: bool = False,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    dset = PointMazeDataset(
        n_rollout=n_rollout,
        transform=transform,
        data_path=data_path,
        normalize_action=normalize_action,
        use_preprocessed=use_preprocessed,
        use_frame_files=use_frame_files,
    )
    dset_train, dset_val, train_slices, val_slices = get_train_val_sliced(
        traj_dataset=dset,
        train_fraction=split_ratio,
        num_frames=num_hist + num_pred,
        frameskip=frameskip,
    )
    datasets = {"train": train_slices, "valid": val_slices}
    traj_dset: dict[str, TrajDataset] = {"train": dset_train, "valid": dset_val}
    return datasets, traj_dset

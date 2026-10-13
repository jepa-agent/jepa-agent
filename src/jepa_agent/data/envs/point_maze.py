"""Point-maze trajectory dataset: tensors on disk with variable-length episodes.

Layout: ``states.pth``, ``actions.pth``, ``seq_lengths.pth`` plus per-episode
frame tensors — either one ``obses/episode_XXX.pth`` per episode or (with
``use_frame_files``) one ``obses/episode_XXX_frame_YYY.pth`` per frame. A
LeRobot v3.0 root (``meta/info.json``) is read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader` instead: states, actions,
lengths and frames all come from the v3 tables and video files.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    get_train_val_sliced,
)
from jepa_agent.hub import resolve_data_path

if TYPE_CHECKING:
    from jepa_agent.data.lerobot import LeRobotV3Reader

log = logging.getLogger(__name__)


class PointMazeDataset(TrajDataset):
    states: torch.Tensor
    actions: torch.Tensor
    proprios: torch.Tensor
    seq_lengths: Any  # tensor from .pth, or of ints from the LeRobot v3.0 reader
    n_rollout: int | None
    _lerobot_episodes: list[int]
    _lerobot_source_episodes: list[int] | None

    def __init__(
        self,
        data_path: str | Path = "data/point_maze",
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
        self.action_scale = action_scale
        self._lerobot: LeRobotV3Reader | None = None
        if (self.data_path / "meta" / "info.json").is_file():
            self._load_lerobot(n_rollout)
        else:
            self._load_legacy(n_rollout)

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

    def _load_legacy(self, n_rollout: int | None) -> None:
        self.states = torch.load(self.data_path / "states.pth", weights_only=True).float()
        self.actions = torch.load(self.data_path / "actions.pth", weights_only=True).float()
        self.actions = self.actions / self.action_scale  # scaled back up in env
        self.seq_lengths = torch.load(self.data_path / "seq_lengths.pth", weights_only=True)

        self.n_rollout = n_rollout
        n = self.n_rollout or len(self.states)
        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.seq_lengths = self.seq_lengths[:n]
        self.proprios = self.states.clone()
        log.info("Loaded %d rollouts", n)

    def _load_lerobot(self, n_rollout: int | None) -> None:
        """The LeRobot v3.0 layout: this folder is one complete dataset (one
        split). ``n_rollout`` keeps the first n episodes of the split."""
        from jepa_agent.data.lerobot import LeRobotV3Reader

        if self.use_preprocessed or self.use_frame_files:
            raise ValueError(
                "use_preprocessed/use_frame_files apply to the legacy .pth layout only"
            )
        reader = LeRobotV3Reader(self.data_path)
        self.n_rollout = n_rollout
        n = self.n_rollout or reader.num_episodes
        episodes = list(range(reader.num_episodes))[:n]
        self._lerobot = reader
        self._lerobot_episodes = episodes
        sources = reader.episode_field("source_episode")
        # per loaded episode, its index in the source dataset; None when the
        # sidecar records none (a v3.0 dataset not written by our converter)
        self._lerobot_source_episodes = (
            [sources[e] for e in episodes] if len(sources) == reader.num_episodes else None
        )
        self.states = reader.column("observation.state")[episodes]
        self.actions = reader.column("action")[episodes] / self.action_scale
        # the valid row count is the episode length; padded rows never enter
        # slicing, get_all_actions or the normalization statistics
        valid_counts = reader.valid_counts
        self.seq_lengths = torch.tensor([valid_counts[e] for e in episodes])
        self.proprios = self.states.clone()
        log.info("Loaded %d rollouts (LeRobot v3.0)", n)

    def set_normalization_stats(
        self,
        *,
        action: tuple[torch.Tensor, torch.Tensor],
        state: tuple[torch.Tensor, torch.Tensor],
        proprio: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Adopt precomputed ``(mean, std)`` per kind and normalize with them.

        The slice factory passes the statistics of the train and val splits
        together — one set over the whole dataset, exactly as the legacy
        loaders compute it. Constructed directly on one split folder, a dataset
        normalizes with that split's own statistics.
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
        if self._lerobot is not None:
            raw_visual = self._lerobot.frames(self._lerobot_episodes[episode_idx], frame_indices)
        elif self.use_frame_files:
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
    """Build train/val slicer datasets.

    A LeRobot v3.0 root carries ``{train,val}`` as one complete dataset per
    split: those are loaded directly and never re-split, and ``n_rollout``
    keeps the first n episodes of each split. With ``normalize_action``, both
    splits share one set of statistics over their valid rows together, exactly
    as the legacy path computes over the whole dataset. Passing one split
    folder itself is refused (its parent is the root). A legacy ``.pth`` root
    is split randomly with ``split_ratio`` as before.
    """
    root = resolve_data_path(data_path)  # once, so an hf:// root resolves before the split joins
    dset_train: TrajDataset
    dset_val: TrajDataset
    if (root / "meta" / "info.json").is_file():
        raise ValueError(
            f"{root} is itself one LeRobot v3.0 dataset (a single split); pass its parent "
            f"{root.parent} (the folder holding the train/ and val/ datasets) instead"
        )
    if (root / "train" / "meta" / "info.json").is_file():
        dset_train = PointMazeDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / "train",
        )
        dset_val = PointMazeDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / "val",
        )
        if normalize_action:
            stats = _combined_stats((dset_train, dset_val))
            dset_train.set_normalization_stats(**stats)
            dset_val.set_normalization_stats(**stats)
        train_slices = TrajSlicerDataset(dset_train, num_hist + num_pred, frameskip)
        val_slices = TrajSlicerDataset(dset_val, num_hist + num_pred, frameskip)
    else:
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


def _combined_stats(
    dsets: Sequence[PointMazeDataset],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """(mean, std) of action/state/proprio over the valid rows of every split.

    The legacy loaders normalize with one set of statistics over the whole
    dataset; this reproduces it over the split folders, so both splits can
    share it. The episodes are merged in source episode order — the order the
    legacy loader stacks them in, which the float reduction follows to its
    last ulp — so the values match the legacy loader's bitwise. A split folder
    whose sidecar records no source episodes keeps folder order, after every
    episode that has one.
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
        # the valid rows the legacy loader computed its statistics over
        blocks = [getattr(dset, attr)[i] for _, dset, i in entries]
        padded = torch.zeros(len(blocks), max(b.shape[0] for b in blocks), blocks[0].shape[-1])
        for row, block in zip(padded, blocks, strict=True):
            row[: block.shape[0]] = block
        stats[name] = PointMazeDataset.get_data_mean_std(padded, lengths)
    return stats

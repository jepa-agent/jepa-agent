"""Two-room (wall) trajectory dataset: tensors on disk, no video decoding.

Layout: ``states.pth``, ``actions.pth``, ``door_locations.pth``,
``wall_locations.pth`` plus per-episode ``obses/episode_XXX.pth`` frame tensors.
A LeRobot v3.0 root (``meta/info.json``) is read through
:class:`jepa_agent.data.lerobot.LeRobotV3Reader` instead: the layout tensors
arrive as the ``layout.door``/``layout.wall`` columns and the frames decode from
the packed lossless video.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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


class TwoRoomDataset(TrajDataset):
    states: torch.Tensor
    actions: torch.Tensor
    proprios: torch.Tensor
    door_locations: torch.Tensor
    wall_locations: torch.Tensor
    n_rollout: int | None
    _lerobot_episodes: list[int]
    _lerobot_source_episodes: list[int] | None

    def __init__(
        self,
        data_path: str | Path = "data/wall_single",
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = False,
        action_scale: float = 1.0,
    ) -> None:
        self.data_path = resolve_data_path(data_path)
        self.transform = transform
        self.action_scale = action_scale
        self.n_rollout = n_rollout
        self._lerobot: LeRobotV3Reader | None = None
        log.info("Loading two-room dataset from %s ...", self.data_path)
        if (self.data_path / "meta" / "info.json").is_file():
            self._load_lerobot(n_rollout)
        else:
            self._load_legacy(n_rollout)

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

    def _load_legacy(self, n_rollout: int | None) -> None:
        self.states = torch.load(self.data_path / "states.pth", weights_only=True)
        self.proprios = self.states.clone()
        self.actions = torch.load(self.data_path / "actions.pth", weights_only=True)
        self.actions = self.actions / self.action_scale
        self.door_locations = torch.load(self.data_path / "door_locations.pth", weights_only=True)
        self.wall_locations = torch.load(self.data_path / "wall_locations.pth", weights_only=True)

        n = self.n_rollout or len(self.states)
        log.info("Loaded %d rollouts", n)

        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.proprios = self.proprios[:n]
        self.door_locations = self.door_locations[:n]
        self.wall_locations = self.wall_locations[:n]

    def _load_lerobot(self, n_rollout: int | None) -> None:
        """The LeRobot v3.0 layout: this folder is one complete dataset (one
        split); layout columns plus lossless packed video. ``n_rollout`` keeps
        the first n episodes of the split."""
        from jepa_agent.data.lerobot import LeRobotV3Reader

        reader = LeRobotV3Reader(self.data_path)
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

        states = reader.column("observation.state")[episodes]
        actions = reader.column("action")[episodes] / self.action_scale
        door = reader.column("layout.door")[episodes]
        wall = reader.column("layout.wall")[episodes]
        # rows past the last recorded state/action are padding (valid=False); the
        # legacy layout stores only the recorded steps, so trim to the valid count
        valid_counts = reader.valid_counts
        traj_len = min(valid_counts[e] for e in episodes)
        if any(valid_counts[e] != traj_len for e in episodes):
            log.warning("episodes carry different valid row counts; trimming all to %d", traj_len)
        # contiguous: strided views would change the reduction order of the
        # normalization statistics by 1 ulp against the legacy layout
        self.states = states[:, :traj_len].contiguous()
        self.proprios = self.states.clone()
        self.actions = actions[:, :traj_len].contiguous()
        self.door_locations = door[:, :traj_len].contiguous()
        self.wall_locations = wall[:, :traj_len].contiguous()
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
        loader computes it. Constructed directly on one split folder, a
        dataset normalizes with that split's own statistics.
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
        if self._lerobot is not None:
            image = self._lerobot.frames(self._lerobot_episodes[idx], frames)  # uint8 HWC
            image = rearrange(image / 255.0, "T H W C -> T C H W")
        else:
            image = torch.load(
                self.data_path / "obses" / f"episode_{idx:03d}.pth", weights_only=True
            )
            image = image[frames] / 255
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        proprio = self.proprios[idx, frames]
        door_location = self.door_locations[idx, frames]
        wall_location = self.wall_locations[idx, frames]
        if self.transform:
            image = self.transform(image)
        obs = {"visual": image, "proprio": proprio}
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
    split_ratio: float = 0.8,
    split_mode: str = "random",
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """Build train/val slicer datasets, split randomly or by folder.

    A LeRobot v3.0 root carries ``{train,val}`` as one complete dataset per
    split: those are loaded directly — regardless of ``split_mode`` — and never
    re-split, and ``n_rollout`` keeps the first n episodes of each split. With
    ``normalize_action``, both splits share one set of statistics over their
    rows together, exactly as the legacy path computes over the whole dataset.
    Passing one split folder itself is refused (its parent is the root). The
    modes below apply to the legacy ``.pth`` root only.
    """
    dset_train: TrajDataset
    dset_val: TrajDataset
    root = resolve_data_path(data_path)  # once, so an hf:// root resolves before the split joins
    if (root / "meta" / "info.json").is_file():
        raise ValueError(
            f"{root} is itself one LeRobot v3.0 dataset (a single split); pass its parent "
            f"{root.parent} (the folder holding the train/ and val/ datasets) instead"
        )
    if (root / "train" / "meta" / "info.json").is_file():
        dset_train = TwoRoomDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / "train",
        )
        dset_val = TwoRoomDataset(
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
    elif split_mode == "random":
        dset = TwoRoomDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=data_path,
            normalize_action=normalize_action,
        )
        dset_train, dset_val, train_slices, val_slices = get_train_val_sliced(
            traj_dataset=dset,
            train_fraction=split_ratio,
            num_frames=num_hist + num_pred,
            frameskip=frameskip,
        )
    elif split_mode == "folder":
        dset_train = TwoRoomDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / "train",
            normalize_action=normalize_action,
        )
        dset_val = TwoRoomDataset(
            n_rollout=n_rollout,
            transform=transform,
            data_path=root / "val",
            normalize_action=normalize_action,
        )
        num_frames = num_hist + num_pred
        train_slices = TrajSlicerDataset(dset_train, num_frames, frameskip)
        val_slices = TrajSlicerDataset(dset_val, num_frames, frameskip)
    else:
        raise ValueError(f"Unknown split_mode '{split_mode}' (expected 'random' or 'folder')")

    datasets = {"train": train_slices, "valid": val_slices}
    traj_dset: dict[str, TrajDataset] = {"train": dset_train, "valid": dset_val}
    return datasets, traj_dset


def _combined_stats(
    dsets: Sequence[TwoRoomDataset],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """(mean, std) of action/state/proprio over the rows of every split.

    The legacy loader normalizes with one set of statistics over the whole
    dataset; this reproduces it over the split folders, so both splits can
    share it. The episodes are stacked in source episode order — the order the
    legacy loader reduces, which the float sum follows to its last ulp — so
    the values match its ``mean/std(dim=(0, 1))`` bitwise. A split folder whose
    sidecar records no source episodes keeps folder order, after every episode
    that has one.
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

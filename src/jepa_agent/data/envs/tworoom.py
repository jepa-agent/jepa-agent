"""Two-room (wall) trajectory dataset: tensors on disk, no video decoding.

Layout: ``states.pth``, ``actions.pth``, ``door_locations.pth``,
``wall_locations.pth`` plus per-episode ``obses/episode_XXX.pth`` frame tensors.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import torch

from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset, get_train_val_sliced
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)


class TwoRoomDataset(TrajDataset):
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
        log.info("Loading two-room dataset from %s ...", self.data_path)
        self.states = torch.load(self.data_path / "states.pth", weights_only=True)
        self.proprios = self.states.clone()
        self.actions = torch.load(self.data_path / "actions.pth", weights_only=True)
        self.actions = self.actions / action_scale
        self.door_locations = torch.load(self.data_path / "door_locations.pth", weights_only=True)
        self.wall_locations = torch.load(self.data_path / "wall_locations.pth", weights_only=True)

        self.n_rollout = n_rollout
        n = self.n_rollout or len(self.states)
        log.info("Loaded %d rollouts", n)

        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.proprios = self.proprios[:n]
        self.door_locations = self.door_locations[:n]
        self.wall_locations = self.wall_locations[:n]

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]
        self.traj_len = self.actions.shape[1]
        if normalize_action:
            self.action_mean = self.actions.mean(dim=(0, 1))
            self.action_std = self.actions.std(dim=(0, 1))
            self.state_mean = self.states.mean(dim=(0, 1))
            self.state_std = self.states.std(dim=(0, 1))
            self.proprio_mean = self.proprios.mean(dim=(0, 1))
            self.proprio_std = self.proprios.std(dim=(0, 1))
        else:
            self.action_mean = torch.zeros(self.action_dim)
            self.action_std = torch.ones(self.action_dim)
            self.state_mean = torch.zeros(self.state_dim)
            self.state_std = torch.ones(self.state_dim)
            self.proprio_mean = torch.zeros(self.proprio_dim)
            self.proprio_std = torch.ones(self.proprio_dim)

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
        image = torch.load(self.data_path / "obses" / f"episode_{idx:03d}.pth", weights_only=True)
        act = self.actions[idx, frames]
        state = self.states[idx, frames]
        proprio = self.proprios[idx, frames]
        door_location = self.door_locations[idx, frames]
        wall_location = self.wall_locations[idx, frames]
        image = image[frames] / 255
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
        return self.states.shape[0] if not self.n_rollout else self.n_rollout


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
    """Build train/val slicer datasets, split randomly or by folder."""
    dset_train: TrajDataset
    dset_val: TrajDataset
    if split_mode == "random":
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
        root = resolve_data_path(data_path)  # once, before the split joins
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

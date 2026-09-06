"""OGBench point-maze (mmbench2) trajectory dataset, temporal-straightening layout.

Same collection layout and conventions as the ManiSkill datasets (``states.pth``
(E, T, 128), ``actions.pth`` (E, T, 16), zero ``proprio.pth``, ``seq_lengths.pth``,
``obses/episode_XXX.pth``, ``manifest.json`` with outgoing actions); only the
real widths differ, and they come from :data:`jepa_agent.envs.ogbench.state.TASKS`.
The generic split/normalization/padding helpers are shared with the ManiSkill
loader.
"""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from einops import rearrange

from jepa_agent.data.envs.maniskill import (
    _check_scripted_padding,
    _mean_std_guarded,
    _split_episode_indices,
)
from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    TrajSubset,
    get_train_val_sliced,
)
from jepa_agent.envs.ogbench.state import TASKS

log = logging.getLogger(__name__)


class OGBenchDataset(TrajDataset):
    def __init__(
        self,
        env_name: str,
        data_path: str,
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = True,
    ) -> None:
        spec = TASKS[env_name]
        self.env_name = env_name
        self.data_path = Path(data_path)
        self.transform = transform

        manifest = json.loads((self.data_path / "manifest.json").read_text())
        self.manifest = manifest
        conventions = manifest["conventions"]
        if conventions["action"] != "outgoing":
            raise ValueError(
                f"{self.data_path} stores '{conventions['action']}' actions; this loader "
                "expects the outgoing convention"
            )
        if conventions["action_dims_real"] != spec.action_dim:
            raise ValueError(
                f"manifest says {conventions['action_dims_real']} real action dims, "
                f"but {env_name} declares {spec.action_dim}"
            )

        states = torch.load(self.data_path / "states.pth", weights_only=True).float()
        actions = torch.load(self.data_path / "actions.pth", weights_only=True).float()
        _check_scripted_padding(manifest, actions, spec.action_dim, env_name)
        self.seq_lengths = torch.load(self.data_path / "seq_lengths.pth", weights_only=True)
        n = n_rollout or len(states)
        self.states = states[:n, :, : spec.state_dim]
        self.actions = actions[:n, :, : spec.action_dim]
        self.seq_lengths = self.seq_lengths[:n]
        # OGBench mazes have no proprioception; a zero placeholder keeps the
        # contract (models ablate it via proprio_encoder: none).
        self.proprios = torch.zeros(self.states.shape[0], self.states.shape[1], 1)
        log.info("Loaded %d rollouts from %s", len(self.seq_lengths), self.data_path)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        valid = torch.cat(
            [self.actions[i, : self.seq_lengths[i]] for i in range(len(self.seq_lengths))]
        )
        valid_states = torch.cat(
            [self.states[i, : self.seq_lengths[i]] for i in range(len(self.seq_lengths))]
        )
        if normalize_action:
            self.action_mean, self.action_std = _mean_std_guarded(valid)
            self.state_mean, self.state_std = _mean_std_guarded(valid_states)
        else:
            self.action_mean = torch.zeros(self.action_dim)
            self.action_std = torch.ones(self.action_dim)
            self.state_mean = torch.zeros(self.state_dim)
            self.state_std = torch.ones(self.state_dim)
        self.proprio_mean = torch.zeros(self.proprio_dim)
        self.proprio_std = torch.ones(self.proprio_dim)
        self.actions = (self.actions - self.action_mean) / self.action_std

    def get_seq_length(self, idx: int) -> int:
        return int(self.seq_lengths[idx])

    def get_all_actions(self) -> torch.Tensor:
        return torch.cat(
            [self.actions[i, : self.seq_lengths[i]] for i in range(len(self.seq_lengths))]
        )

    def get_frames(self, idx: int, frames):
        obs = {
            "visual": self.load_visual_frames(idx, frames),
            "proprio": self.proprios[idx, frames],
        }
        return obs, self.actions[idx, frames], self.states[idx, frames], {}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)

    def load_visual_frames(self, episode_idx: int, frame_indices) -> torch.Tensor:
        path = self.data_path / "obses" / f"episode_{episode_idx:03d}.pth"
        episode = torch.load(path, map_location="cpu", weights_only=True)
        visual = episode[list(frame_indices)] / 255.0
        visual = rearrange(visual, "T H W C -> T C H W")
        return self.transform(visual) if self.transform else visual


def load_ogbench_slice_train_val(
    transform: Callable | None,
    env_name: str,
    data_path: str,
    n_rollout: int | None = None,
    normalize_action: bool = True,
    split_ratio: float = 0.9,
    train_splits: Sequence[str] | None = None,
    val_splits: Sequence[str] | None = None,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """Named mmbench2 splits (``train_splits``/``val_splits`` via the manifest) or,
    when both are null, an episode-level random split."""
    dset = OGBenchDataset(
        env_name=env_name,
        data_path=data_path,
        n_rollout=n_rollout,
        transform=transform,
        normalize_action=normalize_action,
    )
    if train_splits or val_splits:
        if not (train_splits and val_splits):
            raise ValueError("set both train_splits and val_splits, or neither")
        if n_rollout is not None:
            raise ValueError("n_rollout does not compose with named splits")
        dset_train: TrajDataset = TrajSubset(
            dset, _split_episode_indices(dset.manifest, train_splits)
        )
        dset_val: TrajDataset = TrajSubset(dset, _split_episode_indices(dset.manifest, val_splits))
        train_slices = TrajSlicerDataset(dset_train, num_hist + num_pred, frameskip)
        val_slices = TrajSlicerDataset(dset_val, num_hist + num_pred, frameskip)
    else:
        dset_train, dset_val, train_slices, val_slices = get_train_val_sliced(
            traj_dataset=dset,
            train_fraction=split_ratio,
            num_frames=num_hist + num_pred,
            frameskip=frameskip,
        )
    datasets = {"train": train_slices, "valid": val_slices}
    traj_dset: dict[str, TrajDataset] = {"train": dset_train, "valid": dset_val}
    return datasets, traj_dset

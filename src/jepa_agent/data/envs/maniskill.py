"""ManiSkill (mmbench2) trajectory dataset in the temporal-straightening layout.

Layout: ``states.pth`` (E, T, 128), ``actions.pth`` (E, T, 16), ``proprio.pth``
(E, T, 1, all zeros), ``seq_lengths.pth``, ``obses/episode_XXX.pth`` (T, H, W, 3)
uint8, plus a ``manifest.json`` recording the conventions (actions are
*outgoing*: ``action[t]`` is taken from frame ``t``).

Both actions and states are zero-padded on disk (16 / 128 wide); the real
widths per task live in :data:`jepa_agent.envs.maniskill.state.TASKS` and are
sliced off here. In the mixed/val splits the action dims past the real width
are live noise from the collection policy, so slicing is load-bearing, not
cosmetic.
"""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    TrajSubset,
    get_train_val_sliced,
)
from jepa_agent.envs.maniskill.state import TASKS

log = logging.getLogger(__name__)

#: mmbench2 splits driven by a scripted policy. Their 16-dim actions are exactly
#: zero past the controller's real width, which pins the real action dim; the
#: mixed/val splits carry live noise in the padding and say nothing.
_SCRIPTED_SPLITS = ("expert",)


def _check_scripted_padding(
    manifest: dict, actions: torch.Tensor, action_dim: int, env_name: str
) -> None:
    """Refuse a collection whose scripted split drives dims past ``action_dim``.

    A live value there means the declared width is wrong, not that the data is
    noisy — ms-push-cube shipped with ``action_dims_real: 4`` while its expert
    split drives all 7 ``pd_ee_delta_pose`` dims.
    """
    ranges = {entry["split"]: entry["global_range"] for entry in manifest["episode_index_map"]}
    for split in _SCRIPTED_SPLITS:
        if split not in ranges:
            continue
        lo, hi = ranges[split]
        tail = actions[lo : hi + 1, :, action_dim:]
        if tail.numel() == 0:
            continue
        live = (tail.abs().amax(dim=(0, 1)) > 1e-8).nonzero().flatten()
        if live.numel():
            dims = (live + action_dim).tolist()
            raise ValueError(
                f"{env_name}: the {split!r} split drives action dims {dims} beyond the "
                f"declared width {action_dim}; the real action dim is at least "
                f"{dims[-1] + 1}. Fix the task's action_dim / control_mode (and the "
                "collection's manifest) rather than slicing these dims off."
            )


def _split_episode_indices(manifest: dict, names: Sequence[str]) -> list[int]:
    """Global episode indices of the named mmbench2 splits, per the manifest."""
    ranges = {entry["split"]: entry["global_range"] for entry in manifest["episode_index_map"]}
    indices: list[int] = []
    for name in names:
        if name not in ranges:
            raise ValueError(f"Split {name!r} not in this collection; known: {sorted(ranges)}")
        lo, hi = ranges[name]
        indices.extend(range(lo, hi + 1))
    return indices


def _mean_std_guarded(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dim stats over (N, D) rows; constant dims get std 1 so they normalize
    to zero instead of dividing by zero (e.g. push-cube's fixed goal height)."""
    mean = data.mean(dim=0)
    std = data.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


class ManiSkillDataset(TrajDataset):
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
                "expects the outgoing convention (convert with --variant dino)"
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
        # Slice the zero/noise padding down to the task's real widths.
        self.states = states[:n, :, : spec.state_dim]
        self.actions = actions[:n, :, : spec.action_dim]
        self.seq_lengths = self.seq_lengths[:n]
        # No proprioception in mmbench2; a zero placeholder keeps the contract
        # (models ablate it via proprio_encoder: none).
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


def load_maniskill_slice_train_val(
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
    """Two split modes: named mmbench2 splits (``train_splits``/``val_splits``,
    resolved through the collection's manifest) or, when both are null, an
    episode-level random split (ratio 0.9 @ seed 42 reproduces
    temporal-straightening's 252/28 partition)."""
    dset = ManiSkillDataset(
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

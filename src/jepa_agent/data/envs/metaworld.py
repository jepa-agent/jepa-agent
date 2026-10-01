"""Meta-World trajectory dataset.

One collection per task, in the DINO-WM on-disk layout with a ``manifest.json``
recording the conventions (mirrors ``data/envs/maniskill.py``)::

    manifest.json      conventions + per-episode labels (success / seed / variation / split)
    states.pth         (E, Tmax, S) float, zero-padded to the longest episode
    actions.pth        (E, Tmax, 4) float, OUTGOING (action[t] is taken from frame t)
    proprios.pth       (E, Tmax, 4) float, the real hand state
    seq_lengths.pth    (E,) int, real per-episode lengths
    obses/episode_XXX.pth  (T, H, W, 3) uint8

State layout is the env's (``obs(39) | native_success(1) | mocap(3) | qpos | qvel |
rand_vec``, ranges recorded in the manifest's ``state_layout``); ``S`` is fixed within a
task's collection. Actions/proprios are normalized (stats over unpadded frames);
states stay raw (the planner compares raw states). Windows are sliced lazily per episode so
the GPU is not starved decoding whole trajectories (``TrajSlicerDataset`` contract).
"""

import json
import logging
from collections.abc import Callable, Sequence

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    TrajSubset,
    get_train_val_sliced,
)
from jepa_agent.envs.metaworld.state import OBS_DIM
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)


def _mean_std_guarded(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dim stats over (N, D) rows; a constant dim gets std 1 (normalizes to 0)."""
    mean = data.mean(dim=0)
    std = data.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


class MetaworldDataset(TrajDataset):
    def __init__(
        self,
        env_name: str,
        data_path: str,
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = True,
    ) -> None:
        self.env_name = env_name
        self.data_path = resolve_data_path(data_path)
        self.transform = transform

        manifest = json.loads((self.data_path / "manifest.json").read_text())
        self.manifest = manifest
        conv = manifest["conventions"]
        if conv.get("action") != "outgoing":
            raise ValueError(
                f"{self.data_path} stores '{conv.get('action')}' actions; this loader "
                "expects the 'outgoing' convention"
            )

        states = torch.load(self.data_path / "states.pth", weights_only=True).float()
        actions = torch.load(self.data_path / "actions.pth", weights_only=True).float()
        proprios = torch.load(self.data_path / "proprios.pth", weights_only=True).float()
        self.seq_lengths = torch.load(self.data_path / "seq_lengths.pth", weights_only=True)
        n = n_rollout or len(states)
        self.states = states[:n]
        self.actions = actions[:n]
        self.proprios = proprios[:n]
        self.seq_lengths = self.seq_lengths[:n]
        log.info("Loaded %d rollouts from %s", len(self.seq_lengths), self.data_path)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]
        if self.state_dim < OBS_DIM + 1:
            raise ValueError(
                f"{env_name}: state_dim {self.state_dim} < obs+success ({OBS_DIM + 1})"
            )

        valid_a = torch.cat([self.actions[i, : self.seq_lengths[i]] for i in range(len(self))])
        valid_s = torch.cat([self.states[i, : self.seq_lengths[i]] for i in range(len(self))])
        valid_p = torch.cat([self.proprios[i, : self.seq_lengths[i]] for i in range(len(self))])
        if normalize_action:
            self.action_mean, self.action_std = _mean_std_guarded(valid_a)
            self.state_mean, self.state_std = _mean_std_guarded(valid_s)
            self.proprio_mean, self.proprio_std = _mean_std_guarded(valid_p)
        else:
            self.action_mean, self.action_std = (
                torch.zeros(self.action_dim),
                torch.ones(self.action_dim),
            )
            self.state_mean, self.state_std = (
                torch.zeros(self.state_dim),
                torch.ones(self.state_dim),
            )
            self.proprio_mean, self.proprio_std = (
                torch.zeros(self.proprio_dim),
                torch.ones(self.proprio_dim),
            )
        # actions/proprios normalized; states raw (the planner compares raw states).
        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    def get_seq_length(self, idx: int) -> int:
        return int(self.seq_lengths[idx])

    def get_all_actions(self) -> torch.Tensor:
        return torch.cat([self.actions[i, : self.get_seq_length(i)] for i in range(len(self))])

    def load_visual_frames(self, episode_idx: int, frame_indices) -> torch.Tensor:
        path = self.data_path / "obses" / f"episode_{episode_idx:03d}.pth"
        episode = torch.load(path, map_location="cpu", weights_only=True)
        visual = episode[list(frame_indices)] / 255.0
        visual = rearrange(visual, "T H W C -> T C H W")
        return self.transform(visual) if self.transform else visual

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


def _split_indices(manifest: dict, names: Sequence[str]) -> list[int]:
    """Global episode indices for the named splits, from per-episode ``episode_split`` labels."""
    labels = manifest.get("episode_split")
    if labels is None:
        raise ValueError("collection has no per-episode 'episode_split'; use a random split")
    want = set(names)
    idx = [i for i, s in enumerate(labels) if s in want]
    if not idx:
        raise ValueError(f"no episodes in splits {names}; labels present: {sorted(set(labels))}")
    return idx


def load_metaworld_slice_train_val(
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
    """Named manifest splits (``train_splits``/``val_splits``) or, when both are null, an
    episode-level random split (ratio @ seed 42, matching the other loaders)."""
    dset = MetaworldDataset(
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
        dset_train: TrajDataset = TrajSubset(dset, _split_indices(dset.manifest, train_splits))
        dset_val: TrajDataset = TrajSubset(dset, _split_indices(dset.manifest, val_splits))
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

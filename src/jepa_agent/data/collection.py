"""One on-disk layout for converted trajectory collections, and the loader over it.

Every collection a converter writes — the mmbench2 ManiSkill and OGBench
point-maze regimes, the LeWM cube episodes — has this layout, so one dataset
class reads them all and the per-env modules only bind their task table::

    states.pth       (E, T, S_disk) float32, zero-padded past the task's real width
    actions.pth      (E, T, A_disk) float32, OUTGOING: action[t] leaves frame t; the
                                    last real step is zero (no NaN survives)
    rewards.pth      (E, T)         float32, incoming, reward[0] = 0
    proprio.pth      (E, T, P_disk) float32; zeros(1) when the source carries none
    seq_lengths.pth  (E,)           int64
    obses/episode_XXX.pth  (T_e, H, W, 3) uint8, trimmed to the real length
    manifest.json    conventions (widths, action convention) + episode_index_map
                     (named splits as inclusive global ranges) + sources

Widths on disk may exceed the real ones (mmbench2 pads to 128/16). The real widths
come from the env's task table — the same table the env uses — and are sliced off
on load. In mmbench2's mixed/val splits the action dims past the real width are
live noise from the collection policy, so slicing is load-bearing, not cosmetic;
the scripted ``expert`` split is exactly zero there, which pins the declared width.
"""

import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import torch
from einops import rearrange

from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    TrajSubset,
    get_train_val_sliced,
)
from jepa_agent.hub import resolve_data_path

log = logging.getLogger(__name__)

#: splits driven by a scripted policy: their actions are exactly zero past the
#: real width, which pins the declared action dim; other splits carry live noise.
SCRIPTED_SPLITS = ("expert",)


class CollectionSpec(Protocol):
    """The real widths of one env's collections — its task object."""

    @property
    def state_dim(self) -> int: ...

    @property
    def action_dim(self) -> int: ...

    @property
    def proprio_dim(self) -> int: ...


def check_scripted_padding(
    manifest: Mapping, actions: torch.Tensor, action_dim: int, env_name: str
) -> None:
    """Refuse a collection whose scripted split drives dims past ``action_dim``.

    A live value there means the declared width is wrong, not that the data is
    noisy — ms-push-cube shipped with ``action_dims_real: 4`` while its expert
    split drives all 7 ``pd_ee_delta_pose`` dims.
    """
    ranges = {entry["split"]: entry["global_range"] for entry in manifest["episode_index_map"]}
    for split in SCRIPTED_SPLITS:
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


def split_episode_indices(manifest: Mapping, names: Sequence[str]) -> list[int]:
    """Global episode indices of the named splits, per the manifest."""
    ranges = {entry["split"]: entry["global_range"] for entry in manifest["episode_index_map"]}
    indices: list[int] = []
    for name in names:
        if name not in ranges:
            raise ValueError(f"Split {name!r} not in this collection; known: {sorted(ranges)}")
        lo, hi = ranges[name]
        indices.extend(range(lo, hi + 1))
    return indices


def mean_std_guarded(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dim stats over (N, D) rows; constant dims get std 1 so they normalize
    to zero instead of dividing by zero (e.g. push-cube's fixed goal height)."""
    mean = data.mean(dim=0)
    std = data.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


# -- loader -------------------------------------------------------------------


class CollectionDataset(TrajDataset):
    """A converted collection at its real widths; ``dset[i]`` is the whole episode."""

    def __init__(
        self,
        spec: CollectionSpec,
        env_name: str,
        data_path: str,
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = True,
    ) -> None:
        self.env_name = env_name
        self.data_path = resolve_data_path(data_path)
        self.transform = transform

        self._lerobot = None
        if (self.data_path / "meta/info.json").is_file():
            from jepa_agent.data.lerobot import LeRobotV3Reader

            self._lerobot = LeRobotV3Reader(self.data_path)
            states = self._lerobot.column("observation.state")
            actions = self._lerobot.column("action")
            proprios = self._lerobot.column("observation.proprio")
            for values, width in (
                (states, spec.state_dim),
                (actions, spec.action_dim),
                (proprios, spec.proprio_dim),
            ):
                if values.shape[-1] != width:
                    raise ValueError(f"{env_name}: LeRobot feature width does not match {width}")
            self.seq_lengths = torch.tensor(self._lerobot.valid_counts)
            self.manifest = {}
        else:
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
            if conventions.get("proprio_dims_real", spec.proprio_dim) != spec.proprio_dim:
                raise ValueError(
                    f"manifest says {conventions['proprio_dims_real']} real proprio dims, "
                    f"but {env_name} declares {spec.proprio_dim}"
                )

            states = torch.load(self.data_path / "states.pth", weights_only=True).float()
            actions = torch.load(self.data_path / "actions.pth", weights_only=True).float()
            proprios = torch.load(self.data_path / "proprio.pth", weights_only=True).float()
            check_scripted_padding(manifest, actions, spec.action_dim, env_name)
            if proprios.shape[-1] < spec.proprio_dim:
                raise ValueError(
                    f"{self.data_path} stores {proprios.shape[-1]}-dim proprio, but {env_name} "
                    f"declares {spec.proprio_dim}"
                )
            self.seq_lengths = torch.load(self.data_path / "seq_lengths.pth", weights_only=True)
        n = n_rollout or len(states)
        # Slice the zero/noise padding down to the task's real widths.
        self.states = states[:n, :, : spec.state_dim]
        self.actions = actions[:n, :, : spec.action_dim]
        self.proprios = proprios[:n, :, : spec.proprio_dim]
        self.seq_lengths = self.seq_lengths[:n]
        log.info("Loaded %d rollouts from %s", len(self.seq_lengths), self.data_path)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        lengths = self.seq_lengths.tolist()
        valid_actions = torch.cat([self.actions[i, : lengths[i]] for i in range(len(lengths))])
        valid_states = torch.cat([self.states[i, : lengths[i]] for i in range(len(lengths))])
        valid_proprios = torch.cat([self.proprios[i, : lengths[i]] for i in range(len(lengths))])
        if normalize_action:
            self.action_mean, self.action_std = mean_std_guarded(valid_actions)
            self.state_mean, self.state_std = mean_std_guarded(valid_states)
            self.proprio_mean, self.proprio_std = mean_std_guarded(valid_proprios)
        else:
            self.action_mean = torch.zeros(self.action_dim)
            self.action_std = torch.ones(self.action_dim)
            self.state_mean = torch.zeros(self.state_dim)
            self.state_std = torch.ones(self.state_dim)
            self.proprio_mean = torch.zeros(self.proprio_dim)
            self.proprio_std = torch.ones(self.proprio_dim)
        # States stay raw (the env restores from them); actions and proprio are
        # what the model consumes, normalized like the other loaders do.
        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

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
        if self._lerobot is not None:
            visual = self._lerobot.frames(episode_idx, list(frame_indices)) / 255.0
        else:
            path = self.data_path / "obses" / f"episode_{episode_idx:03d}.pth"
            episode = torch.load(path, map_location="cpu", weights_only=True)
            visual = episode[list(frame_indices)] / 255.0
        visual = rearrange(visual, "T H W C -> T C H W")
        return self.transform(visual) if self.transform else visual


def load_collection_slice_train_val(
    spec: CollectionSpec,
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
    """Two split modes: named splits (``train_splits``/``val_splits``, resolved
    through the manifest) or, when both are null, an episode-level random split
    (ratio 0.9 @ seed 42 reproduces temporal-straightening's 252/28 partition)."""
    root = resolve_data_path(data_path)
    if (root / "meta/info.json").is_file():
        raise ValueError("data_path is a single LeRobot split; pass its parent")
    if (root / "train/meta/info.json").is_file():
        train = CollectionDataset(spec, env_name, str(root / "train"), n_rollout, transform, False)
        val = CollectionDataset(spec, env_name, str(root / "val"), n_rollout, transform, False)
        # Legacy CollectionWriter stores train first, then val, each in file order.
        # Preserve that reduction order for bitwise torch statistics.
        if normalize_action:
            for name, attr in (("action", "actions"), ("state", "states"), ("proprio", "proprios")):
                rows = torch.cat(
                    [
                        getattr(d, attr)[i, : d.get_seq_length(i)]
                        for d in (train, val)
                        for i in range(len(d))
                    ]
                )
                mean, std = mean_std_guarded(rows)
                for d in (train, val):
                    setattr(d, f"{name}_mean", mean)
                    setattr(d, f"{name}_std", std)
                    if name != "state":
                        setattr(d, attr, (getattr(d, attr) - mean) / std)
        return (
            {
                "train": TrajSlicerDataset(train, num_hist + num_pred, frameskip),
                "valid": TrajSlicerDataset(val, num_hist + num_pred, frameskip),
            },
            {"train": train, "valid": val},
        )
    dset = CollectionDataset(
        spec,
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
            dset, split_episode_indices(dset.manifest, train_splits)
        )
        dset_val: TrajDataset = TrajSubset(dset, split_episode_indices(dset.manifest, val_splits))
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


# -- writer -------------------------------------------------------------------


@dataclass
class Episode:
    """One trajectory as a converter hands it to the writer: real length, widths at
    least the task's real ones (mmbench2 keeps its 128/16 padding)."""

    states: torch.Tensor  # (T, S)
    actions: torch.Tensor  # (T, A) outgoing; the last real step zero
    rewards: torch.Tensor  # (T,) incoming; reward[0] = 0
    frames: torch.Tensor  # (T, H, H, 3) uint8
    proprio: torch.Tensor | None = None  # (T, P); None when the source carries none


class CollectionWriter:
    """Accumulates episodes split by split — frames go to disk as they arrive, the
    low-dim tensors are padded and written once at :meth:`write`. Every check that
    can fail fails before a tensor file exists, so a misdeclared width is never
    baked into a manifest."""

    def __init__(self, spec: CollectionSpec, env_name: str, out: Path) -> None:
        self.spec, self.env_name, self.out = spec, env_name, out
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.proprios: list[torch.Tensor] = []
        self.index_map: list[dict] = []
        self.sources: list[dict] = []
        self.image_size: int | None = None

    def add_split(self, split: str, episodes: Iterable[Episode], source: Mapping) -> None:
        """Append every episode of ``split`` (in order; it fixes the global numbering)."""
        first = len(self.states)
        (self.out / "obses").mkdir(parents=True, exist_ok=True)
        for episode in episodes:
            self._add_episode(split, episode)
        if len(self.states) == first:
            raise ValueError(f"{self.env_name}/{split}: no episodes")
        last = len(self.states) - 1
        self.index_map.append(
            {"split": split, "n_episodes": last - first + 1, "global_range": [first, last]}
        )
        self.sources.append({"split": split, **source})
        lengths = sorted({len(s) for s in self.states[first:]})
        log.info("%s/%s: %d episodes (T=%s)", self.env_name, split, last - first + 1, lengths)

    def _add_episode(self, split: str, ep: Episode) -> None:
        spec, t = self.spec, len(ep.states)
        if t == 0:
            raise ValueError(f"{self.env_name}/{split}: empty episode")
        if not (len(ep.actions) == len(ep.rewards) == len(ep.frames) == t):
            raise ValueError(f"{self.env_name}/{split}: tensors of unequal length")
        if ep.frames.dtype != torch.uint8 or ep.frames.ndim != 4 or ep.frames.shape[3] != 3:
            raise ValueError(f"{self.env_name}/{split}: frames must be (T, H, W, 3) uint8")
        if ep.frames.shape[1] != ep.frames.shape[2]:
            raise ValueError(f"{self.env_name}/{split}: frames must be square")
        if self.image_size is None:
            self.image_size = int(ep.frames.shape[1])
        elif ep.frames.shape[1] != self.image_size:
            raise ValueError(f"{self.env_name}/{split}: frame size changed mid-collection")
        if ep.states.shape[1] < spec.state_dim or ep.actions.shape[1] < spec.action_dim:
            raise ValueError(
                f"{self.env_name}/{split}: states/actions narrower than the declared widths"
            )
        live_state = int((ep.states.abs().amax(dim=0) > 0).nonzero().max().item()) + 1
        if live_state > spec.state_dim:
            raise ValueError(
                f"{self.env_name}/{split}: state columns live up to {live_state} but the "
                f"layout is {spec.state_dim} wide"
            )
        if split.removeprefix("val-") in SCRIPTED_SPLITS:
            tail = torch.nan_to_num(ep.actions[:, spec.action_dim :])
            live = (tail.abs().amax(dim=0) > 1e-8).nonzero().flatten()
            if live.numel():
                dims = (live + spec.action_dim).tolist()
                raise ValueError(
                    f"{self.env_name}: the {split!r} split drives action dims {dims} beyond "
                    f"the declared width {spec.action_dim}; the real action dim is at least "
                    f"{dims[-1] + 1}."
                )
        proprio = ep.proprio if ep.proprio is not None else torch.zeros(t, 1)
        if len(proprio) != t or proprio.shape[1] < spec.proprio_dim:
            raise ValueError(f"{self.env_name}/{split}: proprio must be (T, >= {spec.proprio_dim})")
        if any(bool(torch.isnan(x).any()) for x in (ep.states, ep.actions, ep.rewards, proprio)):
            raise ValueError(f"{self.env_name}/{split}: NaN in an episode's tensors")
        idx = len(self.states)
        self.states.append(ep.states.float())
        self.actions.append(ep.actions.float())
        self.rewards.append(ep.rewards.float())
        self.proprios.append(proprio.float())
        # clone(), not contiguous(): a dim-0 slice is already contiguous, and
        # torch.save of a view serializes the WHOLE source storage per episode.
        torch.save(ep.frames.clone(), self.out / "obses" / f"episode_{idx:03d}.pth")

    @staticmethod
    def _pad(seqs: Sequence[torch.Tensor], t_max: int) -> torch.Tensor:
        out = torch.zeros((len(seqs), t_max, *seqs[0].shape[1:]), dtype=seqs[0].dtype)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = s
        return out

    def manifest(
        self, task: str, actions: torch.Tensor, states: torch.Tensor, proprios: torch.Tensor
    ) -> dict:
        return {
            "schema_version": 2,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "task": self.out.name,
            "source_task": task,
            "env_name": self.env_name,
            "conventions": {
                "action": "outgoing",
                "action_boundary": "zero",
                "action_dims_on_disk": int(actions.shape[-1]),
                "action_dims_real": self.spec.action_dim,
                "state_dims_on_disk": int(states.shape[-1]),
                "state_dims_real": self.spec.state_dim,
                "proprio_dims_on_disk": int(proprios.shape[-1]),
                "proprio_dims_real": self.spec.proprio_dim,
                "reward": "incoming",
                "image": {"layout": "THWC", "size": self.image_size, "dtype": "uint8"},
                "episode_shape": "padded+seq_lengths",
            },
            "episode_index_map": self.index_map,
            "sources": self.sources,
        }

    def write(self, task: str) -> dict:
        if not self.states:
            raise ValueError(f"{self.env_name}: nothing to write")
        lengths = torch.tensor([len(s) for s in self.states], dtype=torch.int64)
        t_max = int(lengths.max())
        states = self._pad(self.states, t_max)
        actions = self._pad(self.actions, t_max)
        rewards = self._pad(self.rewards, t_max)
        proprios = self._pad(self.proprios, t_max)
        manifest = self.manifest(task, actions, states, proprios)
        check_scripted_padding(manifest, actions, self.spec.action_dim, self.env_name)
        torch.save(states, self.out / "states.pth")
        torch.save(actions, self.out / "actions.pth")
        torch.save(rewards, self.out / "rewards.pth")
        torch.save(proprios, self.out / "proprio.pth")
        torch.save(lengths, self.out / "seq_lengths.pth")
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        log.info("wrote %d episodes (T_max=%d) to %s", len(lengths), t_max, self.out)
        return manifest

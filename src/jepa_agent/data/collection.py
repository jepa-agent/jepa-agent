"""Converted trajectory collections: one LeRobot v3.0 dataset per named split.

The mmbench2 ManiSkill and OGBench point-maze regimes, the LeWM cube episodes and
the Meta-World collections all share this layout, so one dataset class reads
them and the per-env modules only bind their task table::

    <collection>/
      <split>/        one LeRobot v3.0 dataset per split (jepa_agent.data.lerobot):
                      expert/, holdout/, ..., val-expert/, ... or train/, val/
      manifest.json   the split names in written order, and every file's sha256

Each split's ``observation.state``, ``action`` (OUTGOING: ``action[t]`` leaves
frame ``t``; the last real step is zero), ``observation.proprio`` and ``reward``
columns may be wider than the task's real widths (mmbench2 pads to 128/16). The
real widths come from the env's task table, the same table the env uses, and are
sliced off on load. In mmbench2's mixed/val splits the action dims past the real
width are live noise from the collection policy, so slicing is load-bearing, not
cosmetic; the scripted ``expert`` split is exactly zero there, which pins the
declared width.

:class:`CollectionWriter` writes a collection: episodes go to a raw staging
folder beside the output, which the frames-kind converter
(:func:`jepa_agent.data.lerobot.convert_staged`) turns into the split datasets.
"""

import json
import logging
import os
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import torch

from jepa_agent.data.lerobot import (
    LeRobotV3Reader,
    collection_out,
    convert_staged,
    converting_path,
    recover_replaced,
    split_root,
    staging_path,
)
from jepa_agent.data.stats import STATS_KINDS, by_kind, check_stats_source, resolve_stats
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.data.visual_obs import VisualObs
from jepa_agent.hub import lock_beside, resolve_data_path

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
    split: str, actions: torch.Tensor, action_dim: int, env_name: str
) -> None:
    """Refuse a scripted split whose actions drive dims past ``action_dim``.

    A live value there means the declared width is wrong, not that the data is
    noisy — ms-push-cube shipped with ``action_dims_real: 4`` while its expert
    split drives all 7 ``pd_ee_delta_pose`` dims.
    """
    if split.removeprefix("val-") not in SCRIPTED_SPLITS:
        return
    if actions.shape[-1] <= action_dim or actions.numel() == 0:
        return
    tail = torch.nan_to_num(actions[..., action_dim:]).reshape(-1, actions.shape[-1] - action_dim)
    live = (tail.abs().amax(dim=0) > 1e-8).nonzero().flatten()
    if live.numel():
        dims = (live + action_dim).tolist()
        raise ValueError(
            f"{env_name}: the {split!r} split drives action dims {dims} beyond the "
            f"declared width {action_dim}; the real action dim is at least "
            f"{dims[-1] + 1}. Fix the task's action_dim / control_mode (and the "
            "collection) rather than slicing these dims off."
        )


def mean_std_guarded(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dim stats over (N, D) rows; constant dims get std 1 so they normalize
    to zero instead of dividing by zero (e.g. push-cube's fixed goal height)."""
    mean = data.mean(dim=0)
    std = data.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


# -- loader -------------------------------------------------------------------


def _padded_cat(blocks: Sequence[torch.Tensor]) -> torch.Tensor:
    """``(E_i, T_i, D)`` blocks -> one ``(sum E_i, max T_i, D)`` zero-padded tensor, in the
    widest dtype among them (float64 states, a replay master, stay exact)."""
    dtype = blocks[0].dtype
    for b in blocks[1:]:
        dtype = torch.promote_types(dtype, b.dtype)
    out = torch.zeros(
        sum(len(b) for b in blocks),
        max(b.shape[1] for b in blocks),
        blocks[0].shape[-1],
        dtype=dtype,
    )
    row = 0
    for b in blocks:
        out[row : row + len(b), : b.shape[1]] = b
        row += len(b)
    return out


#: The camera a collection records when its manifest names none: every collection
#: written before manifests carried ``view`` is the task's side camera.
DEFAULT_VIEW = "side"


def collection_view(reader: LeRobotV3Reader) -> str:
    """The camera a collection's own video records: the ``view`` its manifest names,
    else the one view its split sources name, else :data:`DEFAULT_VIEW`."""
    manifest = reader.sidecar.get("source_manifest", {})
    if manifest.get("view"):
        return str(manifest["view"])
    named = {str(s["view"]) for s in manifest.get("sources", []) if s.get("view")}
    return named.pop() if len(named) == 1 else DEFAULT_VIEW


def view_path(split_path: str | Path, view: str) -> Path:
    """Where a split's frames from camera ``view`` live: the sibling collection
    ``<collection>-<view>`` holds the same episodes, split by split, with its own video
    (``<root>/<collection>/<split>`` -> ``<root>/<collection>-<view>/<split>``)."""
    split_path = Path(os.path.abspath(split_path))  # "." or "x/.." name no collection
    return split_path.parent.with_name(f"{split_path.parent.name}-{view}") / split_path.name


def _same_episodes(own: LeRobotV3Reader, other: LeRobotV3Reader, count: int) -> bool:
    """Whether ``other`` holds ``own``'s first ``count`` episodes: their valid counts, and
    their states over those rows (a render copies its source's states)."""
    if own.valid_counts[:count] != other.valid_counts[:count] or other.num_episodes < count:
        return False
    mine, theirs = own.column("observation.state"), other.column("observation.state")
    return all(
        torch.equal(mine[e, :n], theirs[e, :n]) for e, n in enumerate(own.valid_counts[:count])
    )


def _view_reader(reader: LeRobotV3Reader, view: str) -> LeRobotV3Reader:
    """The reader of ``view``'s frames for ``reader``'s split: itself for the view it
    records, else the sibling collection's, which must record ``view``."""
    own = collection_view(reader)
    if view == own:
        return reader
    path = view_path(reader.root, view)
    if not (path / "meta" / "info.json").is_file():
        raise FileNotFoundError(
            f"{reader.root} records the {own!r} view and has no {view!r} sibling at {path}"
        )
    sibling = LeRobotV3Reader(path)
    if collection_view(sibling) != view:
        raise ValueError(f"{path} records the {collection_view(sibling)!r} view, not {view!r}")
    return sibling


class CollectionDataset(VisualObs, TrajDataset):
    """Named splits of a collection, concatenated in the given order, at the task's
    real widths (``spec``; None keeps the stored widths). ``dset[i]`` is the whole
    episode.

    ``views`` names the camera views whose RGB frames are stacked on the channel axis,
    in order. The view a collection records (:func:`collection_view`) is read from its
    own video; every other view from the sibling collection at :func:`view_path`, which
    must hold the same episodes. None reads the collection's own video alone.

    A frame cache is read for every view, each from its own collection's split. A feature
    cache holds one camera's frozen features, so it is refused when ``views`` names a
    camera other than the collection's own."""

    def __init__(
        self,
        spec: CollectionSpec | None,
        env_name: str,
        data_path: str | Path | Sequence[str | Path],
        n_rollout: int | None = None,
        transform: Callable | None = None,
        normalize_action: bool = True,
        views: Sequence[str] | None = None,
        frame_cache: bool = False,
        frozen_features: str | None = None,
    ) -> None:
        self.env_name = env_name
        self.transform = transform
        paths = [data_path] if isinstance(data_path, str | Path) else list(data_path)
        self.readers = [LeRobotV3Reader(resolve_data_path(p)) for p in paths]
        self.data_path = self.readers[0].root
        self.views = list(views or ())
        if len(set(self.views)) != len(self.views):
            raise ValueError(f"views must be distinct, got {self.views}")
        # the episodes loaded from each split: n_rollout keeps the first ones
        budget = n_rollout or sum(r.num_episodes for r in self.readers)
        loaded = []
        for reader in self.readers:
            loaded.append(min(reader.num_episodes, budget))
            budget -= loaded[-1]
        # one reader list per view, aligned with self.readers episode by episode: the
        # collection's own reader for the view it records, the sibling for any other (a
        # split none of whose episodes are loaded needs none: its own reader stands in)
        self.view_readers = [
            [_view_reader(r, view) if n else r for r, n in zip(self.readers, loaded, strict=True)]
            for view in self.views
        ]
        # a sibling holds the episodes loaded from its split (a render of a prefix serves
        # it): the same lengths and states, so two shards of one length do not pair
        for readers in self.view_readers:
            for own, other, count in zip(self.readers, readers, loaded, strict=True):
                if other is not own and not _same_episodes(own, other, count):
                    raise ValueError(f"{other.root} does not match {own.root} episode by episode")
        columns: dict[str, list[torch.Tensor]] = {"states": [], "actions": [], "proprios": []}
        for reader in self.readers:
            proprio_key = "observation.proprio"
            if proprio_key not in reader.info["features"]:
                raise ValueError(f"{reader.root}: no {proprio_key} column")
            conventions = reader.sidecar.get("source_manifest", {}).get("conventions", {})
            if conventions.get("action", "outgoing") != "outgoing":
                raise ValueError(
                    f"{reader.root} stores {conventions['action']!r} actions; this loader "
                    "expects the outgoing convention"
                )
            if spec is not None:  # the collector's declared real widths must be the task's
                for key, width in (
                    ("action_dims_real", spec.action_dim),
                    ("proprio_dims_real", spec.proprio_dim),
                ):
                    if key in conventions and conventions[key] != width:
                        raise ValueError(
                            f"{reader.root}: the collection says {conventions[key]} real "
                            f"{key.split('_')[0]} dims, but {env_name} declares {width}"
                        )
            actions = reader.column("action")
            split = str(reader.sidecar.get("split", reader.root.name))
            if spec is not None:
                check_scripted_padding(split, actions, spec.action_dim, env_name)
            for name, values in (
                ("states", reader.column("observation.state")),
                ("actions", actions),
                ("proprios", reader.column(proprio_key)),
            ):
                columns[name].append(values)
        #: (reader, episode) of every loaded episode, for its frames
        self._episodes = [(r, e) for r in self.readers for e in range(r.num_episodes)]
        lengths = [n for r in self.readers for n in r.valid_counts]
        n = n_rollout or len(lengths)
        self._episodes = self._episodes[:n]
        states, actions, proprios = (_padded_cat(columns[k])[:n] for k in columns)
        if spec is not None:
            for values, width, what in (
                (states, spec.state_dim, "state"),
                (actions, spec.action_dim, "action"),
                (proprios, spec.proprio_dim, "proprio"),
            ):
                if values.shape[-1] < width:
                    raise ValueError(
                        f"{env_name}: stored {what} is {values.shape[-1]} wide, but the task "
                        f"declares {width}"
                    )
            # Slice the zero/noise padding down to the task's real widths.
            states = states[..., : spec.state_dim]
            actions = actions[..., : spec.action_dim]
            proprios = proprios[..., : spec.proprio_dim]
        self.states, self.actions, self.proprios = states, actions, proprios
        self.seq_lengths = torch.tensor(lengths[:n])
        log.info("Loaded %d rollouts from %s", len(self.seq_lengths), ", ".join(map(str, paths)))
        self.attach_caches(frame_cache=frame_cache, frozen_features=frozen_features)

        self.action_dim = self.actions.shape[-1]
        self.state_dim = self.states.shape[-1]
        self.proprio_dim = self.proprios.shape[-1]

        if normalize_action:
            self.set_normalization_stats(
                action=mean_std_guarded(self.valid_rows(self.actions)),
                state=mean_std_guarded(self.valid_rows(self.states)),
                proprio=mean_std_guarded(self.valid_rows(self.proprios)),
            )
        else:
            self.set_normalization_stats(
                action=(torch.zeros(self.action_dim), torch.ones(self.action_dim)),
                state=(torch.zeros(self.state_dim), torch.ones(self.state_dim)),
                proprio=(torch.zeros(self.proprio_dim), torch.ones(self.proprio_dim)),
            )

    def valid_rows(self, values: torch.Tensor) -> torch.Tensor:
        """The unpadded rows of every episode, in order, as ``(N, D)``."""
        return torch.cat([values[i, : self.get_seq_length(i)] for i in range(len(self))])

    def set_normalization_stats(
        self,
        *,
        action: tuple[torch.Tensor, torch.Tensor],
        state: tuple[torch.Tensor, torch.Tensor],
        proprio: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Adopt ``(mean, std)`` per kind. States stay raw (the env restores from
        them); actions and proprio, what the model consumes, are normalized. The
        split factory calls it on splits built without normalization (their
        identity statistics leave the values exact)."""
        self.action_mean, self.action_std = action
        self.state_mean, self.state_std = state
        self.proprio_mean, self.proprio_std = proprio
        self.actions = (self.actions - self.action_mean) / self.action_std
        self.proprios = (self.proprios - self.proprio_mean) / self.proprio_std

    def get_seq_length(self, idx: int) -> int:
        return int(self.seq_lengths[idx])

    def get_all_actions(self) -> torch.Tensor:
        return self.valid_rows(self.actions)

    @property
    def other_view_readers(self) -> list[LeRobotV3Reader]:
        """The readers of views other than the splits' own cameras (sibling collections)."""
        return [
            v
            for readers in self.view_readers
            for v in readers
            if all(v is not r for r in self.readers)
        ]

    @property
    def loaded_readers(self) -> list[LeRobotV3Reader]:
        """The splits with episodes ``n_rollout`` keeps."""
        return [r for r in self.readers if any(owner is r for owner, _ in self._episodes)]

    @property
    def frame_readers(self) -> list[LeRobotV3Reader]:
        """Each view's reader of every loaded split: with ``views``, the splits' own
        readers serve frames only for the view they record."""
        if not self.view_readers:
            return self.loaded_readers
        loaded = [k for k, r in enumerate(self.readers) if any(r is q for q in self.loaded_readers)]
        return [readers[k] for readers in self.view_readers for k in loaded]

    def _reader_episode(self, idx: int) -> tuple[LeRobotV3Reader, int]:
        return self._episodes[idx]

    def get_frames(self, idx: int, frames):
        obs = {**self.load_visual_obs(idx, frames), "proprio": self.proprios[idx, frames]}
        return obs, self.actions[idx, frames], self.states[idx, frames], {}

    def __getitem__(self, idx: int):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self) -> int:
        return len(self.seq_lengths)

    def load_raw_frames(self, episode_idx: int, frame_indices) -> torch.Tensor:
        reader, episode = self._reader_episode(episode_idx)
        indices = list(frame_indices)
        if self.view_readers:  # every view's RGB, stacked on the channel axis
            index = self.readers.index(reader)
            return torch.cat([v[index].frames(episode, indices) for v in self.view_readers], -1)
        return reader.frames(episode, indices)


def load_collection_slice_train_val(
    spec: CollectionSpec | None,
    transform: Callable | None,
    env_name: str,
    data_path: str,
    n_rollout: int | None = None,
    normalize_action: bool = True,
    train_splits: Sequence[str] = ("train",),
    val_splits: Sequence[str] = ("val",),
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    window_stride: int = 1,
    stats_from: str = "train",
    stats_splits: Sequence[str] | None = None,
    norm_stats: Mapping[str, Any] | None = None,
    views: Sequence[str] | None = None,
    frame_cache: bool = False,
    frozen_features: str | None = None,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """Train on the named ``train_splits`` (concatenated in order), validate on
    ``val_splits``. ``n_rollout`` keeps the first n episodes of each side. With
    ``normalize_action`` both sides normalize with one set of statistics over
    the valid rows of the training side (``stats_from="train"``), of both
    sides, train then val (``"train_val"``, the pre-convention rule), or of the
    named ``stats_splits`` instead (so runs that load different splits can share
    one normalization). A checkpoint's ``norm_stats`` are adopted instead, with
    a warning when they differ from the computed ones
    (:mod:`jepa_agent.data.stats`). ``views``: see :class:`CollectionDataset`.
    ``frame_cache`` reads each split's frame cache instead of its video,
    ``frozen_features`` its feature cache of that name
    (:mod:`jepa_agent.data.feature_cache`). ``window_stride`` is passed to the
    slicers (see :class:`~jepa_agent.data.traj_dataset.TrajSlicerDataset`)."""
    check_stats_source(stats_from)
    root = split_root(data_path)
    train, val = (
        CollectionDataset(
            spec,
            env_name,
            [root / s for s in names],
            n_rollout,
            transform,
            normalize_action=False,
            views=views,
            frame_cache=frame_cache,
            frozen_features=frozen_features,
        )
        for names in (train_splits, val_splits)
    )
    if normalize_action or norm_stats is not None:
        computed: dict[str, torch.Tensor] | None = None
        if normalize_action:
            if stats_splits is not None:
                sides: tuple[CollectionDataset, ...] = (
                    CollectionDataset(
                        spec, env_name, [root / s for s in stats_splits], normalize_action=False
                    ),
                )
            else:
                sides = (train,) if stats_from == "train" else (train, val)
            computed = {}
            for kind, attr in STATS_KINDS:
                rows = torch.cat([d.valid_rows(getattr(d, attr)) for d in sides])
                computed[f"{kind}_mean"], computed[f"{kind}_std"] = mean_std_guarded(rows)
        stats = by_kind(resolve_stats(computed, norm_stats, env_name))
        for d in (train, val):
            d.set_normalization_stats(**stats)
    return (
        {
            "train": TrajSlicerDataset(
                train, num_hist + num_pred, frameskip, window_stride=window_stride
            ),
            "valid": TrajSlicerDataset(
                val, num_hist + num_pred, frameskip, window_stride=window_stride
            ),
        },
        {"train": train, "valid": val},
    )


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
    """Accumulates episodes split by split into a raw staging folder beside ``out``
    (frames go to disk as they arrive; the low-dim tensors are padded and written
    once at :meth:`write`), then converts it into the collection at ``out`` and
    removes the staging folder. Every check that can fail fails before a tensor
    file exists, so a misdeclared width is never baked into a collection."""

    def __init__(
        self,
        spec: CollectionSpec,
        env_name: str,
        out: Path,
        fps: int = 10,
        view: str = DEFAULT_VIEW,
        *,
        overwrite: bool = False,
        inputs: Sequence[str | Path] = (),
    ) -> None:
        """``view`` names the camera the frames record (the manifest keeps it, so a loader
        knows which view is the collection's own). ``out`` must not hold a collection unless
        ``overwrite``, and neither it nor its working folders may be, hold or sit inside any
        of ``inputs``, the folders the collection is made from. A lock beside ``out`` keeps
        a second writer of it out until :meth:`write` or :meth:`discard`."""
        self.spec, self.env_name, self.fps = spec, env_name, fps
        self.final = collection_out(out)
        self.view = view
        self.out = staging_path(self.final)
        targets = [p.resolve() for p in (self.final, self.out, converting_path(self.final))]
        for source in inputs:
            used = Path(source).resolve()
            for target in targets:
                if target.is_relative_to(used) or used.is_relative_to(target):
                    raise ValueError(
                        f"{target} is, holds or sits inside {source}, which this collection is "
                        "made from; write it elsewhere"
                    )
        self.final.parent.mkdir(parents=True, exist_ok=True)
        self._lock: int | None = lock_beside(self.final)
        try:
            recover_replaced(self.final)  # a swap killed partway put right first
            if self.final.exists() and any(self.final.iterdir()) and not overwrite:
                raise FileExistsError(f"{self.final} exists; pass overwrite to replace it")
            if self.out.exists():  # left by an interrupted run
                shutil.rmtree(self.out)
        except BaseException:
            self.release()
            raise
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.proprios: list[torch.Tensor] = []
        self.index_map: list[dict] = []
        self.sources: list[dict] = []
        self.image_size: int | None = None

    def add_split(self, split: str, episodes: Iterable[Episode], source: Mapping) -> None:
        """Append every episode of ``split`` (in order; it fixes the global numbering).
        ``split`` names a folder of the collection: one plain name, not hidden."""
        if not split or split.startswith(".") or Path(split).name != split or "\\" in split:
            raise ValueError(f"a split name is one folder name, got {split!r}")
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
        # float64 states (a simulator replay master, or a render of one) stay exact
        states = ep.states if ep.states.dtype == torch.float64 else ep.states.float()
        if self.states and states.dtype != self.states[0].dtype:
            raise ValueError(
                f"{self.env_name}/{split}: {states.dtype} states after {self.states[0].dtype} ones"
            )
        self.states.append(states)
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
            "task": self.final.name,
            "source_task": task,
            "env_name": self.env_name,
            "view": self.view,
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

    def write(self, task: str, extras: Mapping[str, str] | None = None) -> dict:
        """Convert the staged episodes into ``out``, replacing what is there; ``extras`` are
        text files (a collector's reports) written at its root and listed in its manifest."""
        if not self.states:
            raise ValueError(f"{self.env_name}: nothing to write")
        lengths = torch.tensor([len(s) for s in self.states], dtype=torch.int64)
        t_max = int(lengths.max())
        states = self._pad(self.states, t_max)
        actions = self._pad(self.actions, t_max)
        rewards = self._pad(self.rewards, t_max)
        proprios = self._pad(self.proprios, t_max)
        manifest = self.manifest(task, actions, states, proprios)
        for entry in self.index_map:
            lo, hi = entry["global_range"]
            check_scripted_padding(
                entry["split"], actions[lo : hi + 1], self.spec.action_dim, self.env_name
            )
        torch.save(states, self.out / "states.pth")
        torch.save(actions, self.out / "actions.pth")
        torch.save(rewards, self.out / "rewards.pth")
        torch.save(proprios, self.out / "proprio.pth")
        torch.save(lengths, self.out / "seq_lengths.pth")
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        convert_staged(
            self.out,
            self.final,
            fps=self.fps,
            task=task,
            robot_type=self.env_name,
            source=f"{self.env_name} collection: "
            + "; ".join(str(source.get("path", source)) for source in self.sources),
            splits={
                entry["split"]: range(entry["global_range"][0], entry["global_range"][1] + 1)
                for entry in self.index_map
            },
            extras=extras,
        )
        self.release()
        log.info("wrote %d episodes (T_max=%d) to %s", len(lengths), t_max, self.final)
        return manifest

    def discard(self) -> None:
        """Remove what an unfinished collection left beside ``out``: the staged episodes
        and the converter's temporary folder. ``out`` itself is left as it was."""
        for path in (self.out, converting_path(self.final)):
            shutil.rmtree(path, ignore_errors=True)
        self.release()

    def release(self) -> None:
        """Let go of ``out`` without writing or discarding: what is staged stays, for a
        collector that keeps an interrupted run's files to inspect."""
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    def __del__(self) -> None:
        # a writer dropped without write() or discard() still lets go of out
        if getattr(self, "_lock", None) is not None:
            self.release()

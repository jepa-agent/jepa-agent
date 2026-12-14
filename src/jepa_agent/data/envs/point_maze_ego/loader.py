"""Egocentric PointMaze collections: one driving trajectory per split.

A collection is a LeRobot v3.0 root (``jepa_agent.data.lerobot``) with a
``train/`` and a ``val/`` dataset, each holding one independently collected
driving trajectory. Each stored frame is five env steps apart and its action is
the five raw 2-D actions of that step, packed into one 10-D row. The collector
(:mod:`jepa_agent.data.envs.point_maze_ego.collect`) writes each trajectory in the raw tensor
layout with a ``manifest.json``; :func:`pack` converts a train/val pair into the
LeRobot root and keeps both manifests in the split sidecars::

    python -m jepa_agent.data.envs.point_maze_ego pack \\
        --train <train collection> --val <val collection> --out <root>

Actions are raw by default (``normalize_action=false``). With
``normalize_action=true`` both splits are scaled with the training trajectory's
statistics, taken per raw action column (thrust, turn) and repeated over the
packed block. Planning re-reads the same root at the stored cadence and exposes
2-D actions with the matching 2-D statistics.
"""

import argparse
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.envs.point_maze import PointMazeDataset
from jepa_agent.data.lerobot import convert_frames, split_root
from jepa_agent.data.stats import (
    NormStats,
    by_kind,
    check_stats_source,
    reduce_action_stats,
    resolve_stats,
    stats_of,
)
from jepa_agent.data.traj_dataset import TrajSlicerDataset
from jepa_agent.envs.pointmaze.manifest import (
    CONTRACT_KEYS,
    read_manifest,
    validate_compatible,
    validate_fields,
)

#: ``source_manifest`` format written by :func:`pack`
PACK_FORMAT = "point-maze-ego-collection-v1"


class PointMazeEgoDataset(PointMazeDataset):
    """One split of an egocentric collection, with its collector manifest."""

    manifest: dict[str, Any]
    action_low: np.ndarray
    action_high: np.ndarray
    stored_frameskip: int | None = None  # set by the planning loader

    def __init__(self, data_path: str | Path, **kwargs: Any) -> None:
        super().__init__(data_path=data_path, normalize_action=False, **kwargs)

    def _load(self, n_rollout: int | None) -> None:
        """The split as :class:`PointMazeDataset` loads it, checked against its collector
        manifest (before any cache is attached)."""
        super()._load(n_rollout)
        sidecar = self.readers[0].sidecar
        source = sidecar.get("source_manifest") or {}
        if source.get("format") != PACK_FORMAT:
            raise ValueError(
                f"{self.data_path} is not an egocentric collection (no {PACK_FORMAT} source "
                "manifest); build one with `python -m jepa_agent.data.envs.point_maze_ego pack`"
            )
        self.manifest = validate_fields(source["splits"][sidecar["split"]])
        self.action_low = np.asarray(self.manifest["action_low"], dtype=np.float64)
        self.action_high = np.asarray(self.manifest["action_high"], dtype=np.float64)
        if self.actions.shape[-1] != 2 * self.manifest["frameskip"]:
            raise ValueError("manifest frameskip disagrees with action width")
        if self.states.shape[-1] != 7:
            raise ValueError("expected seven-column egocentric states")
        packed = torch.cat(
            [self.actions[i, : int(n)] for i, n in enumerate(self.seq_lengths)]
        ).reshape(-1, 2)
        if (
            not torch.isfinite(packed).all()
            or torch.any(packed < torch.as_tensor(self.action_low, dtype=packed.dtype))
            or torch.any(packed > torch.as_tensor(self.action_high, dtype=packed.dtype))
        ):
            raise ValueError("dataset actions violate manifest bounds")


def load_point_maze_ego_train_val(
    transform: Callable | None = None,
    data_path: str = "data/point_maze_ego_umaze",
    n_rollout: int | None = None,
    normalize_action: bool = False,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    env_config: Any = None,
    stats_from: str = "train",
    norm_stats: Mapping[str, Any] | None = None,
    frame_cache: bool = False,
    frozen_features: str | None = None,
) -> tuple[dict[str, TrajSlicerDataset], dict[str, PointMazeEgoDataset]]:
    """Train/val slicers over the root's ``train/`` and ``val/`` trajectories.

    Actions stay raw unless ``normalize_action`` is set; then both splits are
    scaled with the training trajectory's statistics (``stats_from="train"``, the
    only rule here), with one mean and std per raw action column repeated over the
    packed block. A checkpoint's ``norm_stats`` are adopted instead
    (:mod:`jepa_agent.data.stats`): the identity for a run that trained raw.
    ``env_config`` (the run's ``env.kwargs``) must agree with the collector
    manifest on geometry, dynamics, actions, and appearance. ``frame_cache`` and
    ``frozen_features`` read each split's caches, as for ``point_maze``
    (:mod:`jepa_agent.data.feature_cache`).
    """
    check_stats_source(stats_from, ("train",))
    if frameskip <= 0:
        raise ValueError("frameskip must be positive")
    root = split_root(data_path)
    datasets = {
        split: PointMazeEgoDataset(
            data_path=root / folder,
            n_rollout=n_rollout,
            transform=transform,
            frame_cache=frame_cache,
            frozen_features=frozen_features,
        )
        for split, folder in (("train", "train"), ("valid", "val"))
    }
    validate_compatible(datasets["train"].manifest, datasets["valid"].manifest)
    if env_config is not None:
        manifest = datasets["train"].manifest
        from jepa_agent.envs.pointmaze.env import MAZE_SPECS

        for key in (*CONTRACT_KEYS, "maze"):
            value = dict(env_config).get(key)
            if value is None:
                continue
            expected = manifest[key]
            if key == "maze":
                value, expected = MAZE_SPECS.get(value, value), MAZE_SPECS.get(expected, expected)
            elif key == "wall_style":
                value = "dense" if value == "landmarks" else value
                expected = "dense" if expected == "landmarks" else expected
            if expected != value:
                raise ValueError(f"egocentric manifest mismatch for env {key}")
    if normalize_action or norm_stats is not None:
        computed = _train_stats(datasets["train"]) if normalize_action else None
        stats = by_kind(resolve_stats(computed, norm_stats, "point_maze_ego"))
        for dataset in datasets.values():
            dataset.set_normalization_stats(**stats)
    slicers = {
        key: TrajSlicerDataset(dataset, num_hist + num_pred, frameskip)
        for key, dataset in datasets.items()
    }
    return slicers, datasets


def _train_stats(dataset: PointMazeEgoDataset) -> NormStats:
    """The training trajectory's statistics. Actions reduce over raw 2-D moves, so
    every move of a packed block shares one mean and std and the planner can
    recover them at the raw width (:func:`reduce_action_stats`)."""
    lengths = dataset.seq_lengths
    moves = torch.cat([dataset.actions[i, : int(n)] for i, n in enumerate(lengths)]).reshape(-1, 2)
    repeats = dataset.action_dim // 2
    if not bool((moves.std(dim=0) > 0).all()):
        raise ValueError("normalize_action needs both action columns to vary in the training data")
    stats = {
        "action_mean": moves.mean(dim=0).repeat(repeats),
        "action_std": moves.std(dim=0).repeat(repeats),
    }
    for kind, values in (("state", dataset.states), ("proprio", dataset.proprios)):
        stats[f"{kind}_mean"], stats[f"{kind}_std"] = dataset.get_data_mean_std(values, lengths)
    return stats


def load_point_maze_ego_planning(
    *, frameskip: int = 5, normalize_action: bool = False, **kwargs: Any
) -> tuple[dict[str, TrajSlicerDataset], dict[str, PointMazeEgoDataset]]:
    """Keep recorded states/actions at the stored cadence; expose 2-D actions.

    ``pointmaze_recorded`` reads the packed actions directly. The planner's
    ActionSpaceSpec needs the raw 2-D width and packs it ``frameskip`` times, so
    the action statistics are reduced to that width (zeros and ones when raw).
    """
    if frameskip <= 0:
        raise ValueError("frameskip must be positive")
    slices, datasets = load_point_maze_ego_train_val(
        frameskip=1, normalize_action=normalize_action, **kwargs
    )
    for dataset in datasets.values():
        if dataset.action_dim != 2 * frameskip:
            raise ValueError("stored action width disagrees with the planning frameskip")
        reduced = reduce_action_stats(stats_of(dataset), 2)
        dataset.stored_frameskip = frameskip
        dataset.action_dim = 2
        dataset.action_mean = reduced["action_mean"]
        dataset.action_std = reduced["action_std"]
    return slices, datasets


# -- packing ---------------------------------------------------------------------------


def pack(train: str | Path, val: str | Path, out: str | Path, *, overwrite: bool = False) -> dict:
    """Convert two raw collections (train, val) into one LeRobot v3.0 root.

    The two trajectories are staged as episodes 0 and 1 of one raw dataset
    beside ``out`` (frames linked, not copied), converted losslessly with
    ``splits={"train": [0], "val": [1]}`` into a folder beside ``out`` that is
    moved into place only once complete, and the staging folders are removed.
    Both collector manifests go into ``source_manifest`` of each split.
    """
    train, val, out = Path(train), Path(val), Path(out).absolute()
    manifests = {"train": read_manifest(train), "val": read_manifest(val)}
    validate_compatible(manifests["train"], manifests["val"])
    if train.resolve() == val.resolve():
        raise ValueError("training and validation collections must be independent")
    for src in (train, val):
        if (
            out.resolve() == src.resolve()
            or out.resolve() in src.resolve().parents
            or src.resolve() in out.resolve().parents
        ):
            raise ValueError(f"--out {out} would contain its own source {src}")
    if (out.exists() or out.is_symlink()) and not overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite=True to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=f".{out.name}.pack-", dir=out.parent))
    staging = workspace / "staging"
    building = workspace / "building" / out.name
    backup = workspace / "previous"
    keep_replacement = False
    (staging / "obses").mkdir(parents=True)
    try:
        lengths, states, actions = [], [], []
        for episode, src in enumerate((train, val)):
            seq = torch.load(src / "seq_lengths.pth", weights_only=True)
            if seq.numel() != 1:
                raise ValueError(f"{src}: expected one trajectory, found {seq.numel()}")
            lengths.append(int(seq[0]))
            states.append(torch.load(src / "states.pth", weights_only=True)[0])
            actions.append(torch.load(src / "actions.pth", weights_only=True)[0])
            (staging / "obses" / f"episode_{episode:03d}.pth").symlink_to(
                (src / "obses" / "episode_000.pth").resolve()
            )
        torch.save(_pad(states), staging / "states.pth")
        torch.save(_pad(actions), staging / "actions.pth")
        torch.save(torch.tensor(lengths, dtype=torch.int64), staging / "seq_lengths.pth")
        (staging / "manifest.json").write_text(
            json.dumps({"format": PACK_FORMAT, "splits": manifests}, indent=2) + "\n"
        )
        summary = convert_frames(
            staging,
            building,
            splits={"train": [0], "val": [1]},
            source=f"egocentric PointMaze driving collection ({manifests['train']['maze']})",
            overwrite=True,
        )
        keep_replacement = True
        if out.exists() or out.is_symlink():
            out.rename(backup)
        try:
            building.rename(out)
        except OSError:
            if backup.exists() or backup.is_symlink():
                backup.rename(out)
            raise
        keep_replacement = False
        return summary
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        # A failed publication leaves the completed replacement available for recovery.
        if not keep_replacement:
            shutil.rmtree(workspace, ignore_errors=True)


def _pad(rows: list[torch.Tensor]) -> torch.Tensor:
    """Stack per-trajectory ``(T_i, D)`` tensors into ``(N, T_max, D)``, zero-padded."""
    out = torch.zeros(
        len(rows), max(r.shape[0] for r in rows), rows[0].shape[-1], dtype=rows[0].dtype
    )
    for i, r in enumerate(rows):
        out[i, : r.shape[0]] = r
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m jepa_agent.data.envs.point_maze_ego")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("pack", help="convert a train/val pair of collections to LeRobot v3.0")
    cmd.add_argument("--train", type=Path, required=True)
    cmd.add_argument("--val", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    summary = pack(args.train, args.val, args.out, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

"""LeRobot dataset format v3.0: a reader for local datasets and a converter.

v3.0 packs many episodes per file. Adopters must not mix train and val, so the
converter writes each split as its own complete v3.0 dataset in its own
subfolder — any tool that loads one dataset sees only that split::

    <out>/
      train/                                   a full v3.0 dataset
        meta/info.json                         fps, features, splits, paths
        meta/tasks.parquet                     task_index -> task string
        meta/episodes/chunk-000/file-000.parquet   one row per episode (+ stats)
        meta/stats.json                        statistics over this split
        meta/jepa_agent.json                   sidecar: split, parent, episodes
        data/chunk-000/file-XXX.parquet        low-dim rows, one file per video file
        videos/observation.image/chunk-000/file-XXX.mp4
      val/                                     a full v3.0 dataset
      <other subset>/                          e.g. pushobj's val_T_blur, val_L, ...
      manifest.json                            sha256 of every source and output file
      README.md                                train on `train`, report on `val`

Episode e's rows of the data table are ``[dataset_from_index, dataset_to_index)``;
its frames are the rows of its video file starting at ``round(from_timestamp *
fps)`` (stream-copied sources may start off the frame grid). Each split
dataset's sidecar carries, with one schema for every source kind, the ``source``,
``license``, ``split`` (its own name), ``parent`` (the output dataset's name),
``converter_version``, and for the frames kind the ``split_rule`` (ratio, seed,
source episode count), plus one entry per episode with its ``source_episode``
and extra per-episode fields (PushT's ``shape``). ``info.json``'s ``splits`` is
``{"<its name>": "0:N"}``, true for that dataset.

The converter (``python -m jepa_agent.data.lerobot convert ...``) has three source
kinds. ``mp4`` is the PushT-family layout — ``<subset>/obses/episode_*.mp4`` plus
``states.pth``, ``rel_actions.pth``, ``abs_actions.pth``, ``velocities.pth``,
``seq_lengths.pkl``, optional ``shapes.pkl```` — one output dataset per source
subset folder, same names (``train``, ``val``, ``val_T_blur``, ...). Episode
mp4s are stream-copied into files of at most ~200 MB with timestamps snapped to
the frame grid, and every decoded frame is verified bit-identical to its source.
``frames`` is the raw ``.pth`` layout — point-maze (``seq_lengths.pth``) and
two-room (``door_locations.pth`` + ``wall_locations.pth``, no
``seq_lengths.pth``; frames beyond the states keep their row with
``valid=False`` and zeroed low-dim) — re-encoded losslessly with
``libx264rgb -qp 0``, a keyframe every 20 frames and at every episode start. It
has no source split, so membership is computed exactly as
``jepa_agent.data.traj_dataset.split_traj_datasets`` on the full dataset
(``--split-ratio``/``--split-seed``, defaults 0.9/42) and written as ``train/``
and ``val/`` datasets, episodes in the order the legacy split's subsets list
them. Float frames are
accepted only as exact 0..255 integers, or rounded with ``round_float``. A
float64 ``states.pth`` (DMC's simulator replay master) stays float64, and a
source ``manifest.json`` (the DMC collector's conventions) is carried into the
sidecar as ``source_manifest``. ffmpeg
is found through ``imageio_ffmpeg.get_ffmpeg_exe()``; sources are probed with
torchcodec, which needs FFmpeg shared libraries (4-7) installed — a system
package, ``conda install ffmpeg``, or the project container. ``ogbench-cube``
reuses the LeWM collection episode iterator and its fixed split (or named
splits of given source episodes), encoding one lossless video per episode in
worker processes. The terminal NaN action becomes zero and remains valid,
matching the raw collection, and a float64 state stays float64.
"""

import argparse
import glob
import hashlib
import json
import logging
import multiprocessing
import os
import pickle
import shutil
import subprocess
import tempfile
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from jepa_agent.data.video_io import forget_videos, get_video_decoder, video_decoder_cls
from jepa_agent.hub import CHECKSUMS, read_checksums, resolve_data_path

log = logging.getLogger(__name__)

#: bumped whenever the converter's output layout changes in a reader-visible way
CONVERTER_VERSION = "1"
#: files of the legacy (DINO-WM) layout, so the not-v3 error can say which layout it found
LEGACY_MARKERS = ("states.pth", "seq_lengths.pth", "seq_lengths.pkl", "obses")
VIDEO_KEY = "observation.image"
#: frames kind: optional per-frame low-dim files and the data-table columns they become
#: (wall's door and wall layout; the proprio and rewards a collection writer stores)
EXTRA_COLUMNS = {
    "door_locations.pth": "layout.door",
    "wall_locations.pth": "layout.wall",
    "proprio.pth": "observation.proprio",
    "proprios.pth": "observation.proprio",
    "rewards.pth": "reward",
}
#: the mp4 (PushT-family) source layout: low-dim files and the columns they map to
PUSHT_LOWDIM_FILES = ("states.pth", "rel_actions.pth", "abs_actions.pth", "velocities.pth")
#: optional per-subset files copied unchanged (mp4 kind)
EXTRA_FILES = ("plan_targets.pkl",)
PUSHT_COLUMNS = {
    "states.pth": "observation.state",
    "velocities.pth": "observation.velocity",
    "rel_actions.pth": "action",
    "abs_actions.pth": "action.absolute",
}
#: join small episode files into video files of at most this size (mp4 kind)
MP4_CHUNK_CAP = 195 * 1024 * 1024
#: cube kind: hard cap on a joined video file; packing targets --chunk-cap-mb
#: (195 MiB by default), leaving room for mp4 container overhead in the join
CUBE_VIDEO_CAP = 200 * 1024 * 1024
#: cube kind: hard cap on one data parquet file, and the packing margin below it
CUBE_DATA_CAP = 100 * 1024 * 1024
CUBE_DATA_PACK_CAP = 95 * 1024 * 1024
#: image statistics are computed over every ``stats_frame_stride``-th frame
STATS_FRAME_STRIDE = 500
#: frames kind: one keyframe at least every 20 frames, and at each episode start
KEYFRAME_INTERVAL = 20
DEFAULT_FPS = 10
#: frames kind: the written train/val split matches what the loaders compute today
DEFAULT_SPLIT_RATIO = 0.9
DEFAULT_SPLIT_SEED = 42


def split_root(data_path: str | Path) -> Path:
    """A collection root, resolved (``hf://`` included): the folder holding one
    LeRobot v3.0 dataset per split. One split folder itself is refused."""
    root = resolve_data_path(data_path)
    if (root / "meta" / "info.json").is_file():
        raise ValueError(
            f"{root} is itself one LeRobot v3.0 dataset (a single split); pass its parent "
            f"{root.parent} (the folder holding the split datasets) instead"
        )
    return root


# -- reader ------------------------------------------------------------------------


class LeRobotV3Reader:
    """Read a local LeRobot v3.0 dataset: parquet tables plus per-file video."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        info = self.root / "meta" / "info.json"
        if not info.is_file():
            # the split folder, or for the point-maze layout its collection root
            hit = next(
                (
                    d / n
                    for d in (self.root, self.root.parent)
                    for n in LEGACY_MARKERS
                    if (d / n).exists()
                ),
                None,
            )
            what = f"{self.root} is not a LeRobot v3.0 dataset (no meta/info.json)"
            if hit is not None:
                where = "it" if hit.parent == self.root else str(hit.parent)
                what += f"; {where} is in the legacy DINO-WM layout ({hit.name})"
            raise FileNotFoundError(
                f"{what}; `bin/ja data fetch <name>` (python -m jepa_agent.hub fetch) "
                "downloads a published collection into $DATASET_DIR, `bin/ja data convert` "
                "(python -m jepa_agent.data.lerobot convert) converts a legacy dataset, and "
                "`python -m jepa_agent.data.envs.maniskill.convert` or "
                "`python -m jepa_agent.data.envs.ogbench.convert` a named-split collection"
            )
        self.info = json.loads(info.read_text())
        sidecar = self.root / "meta" / "jepa_agent.json"
        self.sidecar: dict[str, Any] = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        episodes = _read_tables(self.root, "meta/episodes/*/*.parquet").sort_by(
            [("episode_index", "ascending")]
        )
        self._data = _read_tables(self.root, "data/*/*.parquet").sort_by([("index", "ascending")])
        self._length: list[int] = episodes.column("length").to_pylist()
        self._from: list[int] = episodes.column("dataset_from_index").to_pylist()
        self._to: list[int] = episodes.column("dataset_to_index").to_pylist()
        self._video = list(
            zip(
                episodes.column(f"videos/{VIDEO_KEY}/chunk_index").to_pylist(),
                episodes.column(f"videos/{VIDEO_KEY}/file_index").to_pylist(),
                episodes.column(f"videos/{VIDEO_KEY}/from_timestamp").to_pylist(),
                strict=True,
            )
        )
        self.fps = int(self.info["fps"])
        self._valid = (
            np.asarray(self._data.column("valid").to_numpy(zero_copy_only=False), dtype=bool)
            if "valid" in self._data.column_names
            else None
        )
        #: raw frames cached beside the split (data/frame_cache.py); None decodes the video
        self.frame_cache: Any = None
        #: a frozen backbone's features cached beside the split (data/feature_cache.py)
        self.feature_cache: Any = None
        self._fingerprint: str | None = None  # episode_fingerprint, computed once

    @property
    def num_episodes(self) -> int:
        return len(self._length)

    @property
    def episode_lengths(self) -> list[int]:
        """Row (frame) count per episode."""
        return self._length

    @property
    def valid_counts(self) -> list[int]:
        """Rows with ``valid=True`` per episode (row counts when there is no column)."""
        if self._valid is None:
            return list(self._length)
        return [int(self._valid[a:b].sum()) for a, b in zip(self._from, self._to, strict=True)]

    def column(self, name: str) -> torch.Tensor:
        """A low-dim feature as a zero-padded ``(E, T_max, D)`` tensor: float64 when
        stored so (a simulator replay master), else float32."""
        feature = self.info["features"][name]
        dim = feature["shape"][0]
        dtype = np.float64 if feature["dtype"] == "float64" else np.float32
        values = np.concatenate(
            [
                np.asarray(
                    (c.flatten() if pa.types.is_fixed_size_list(c.type) else c).to_numpy(
                        zero_copy_only=False
                    )
                )
                for c in self._data.column(name).chunks
            ]
        ).astype(dtype, copy=False)
        values = values.reshape(-1, dim)
        padded = np.zeros((self.num_episodes, max(self._length, default=0), dim), dtype=dtype)
        for e, (a, b) in enumerate(zip(self._from, self._to, strict=True)):
            padded[e, : b - a] = values[a:b]
        return torch.from_numpy(padded)

    def episode_field(self, name: str, default: Any = None) -> list[Any]:
        """A per-episode sidecar field (e.g. PushT's ``shape``); ``default`` when absent."""
        return [ep.get(name, default) for ep in self.sidecar.get("episodes", [])]

    def frames(self, episode: int, indices: Sequence[int]) -> torch.Tensor:
        """Frames of one episode by position: uint8 ``(T, H, W, C)``, read from the frame
        cache when one is attached (:meth:`attach_frame_cache`), decoded from the video
        otherwise (:meth:`decode`) -- the same pixels either way."""
        if self.frame_cache is not None:
            return self.frame_cache.rows(episode, [int(i) for i in indices])
        return self.decode(episode, indices)

    def decode(self, episode: int, indices: Sequence[int]) -> torch.Tensor:
        """Frames of one episode by position decoded from the video, never from a cache:
        uint8 ``(T, H, W, C)``. The episode's first frame sits at
        ``round(from_timestamp * fps)`` in its video file (stream-copied sources may start
        off the frame grid)."""
        path = self._video_file(episode)
        first = round(self._video[episode][2] * self.fps)
        decoder = get_video_decoder(path)
        return decoder.get_frames_at(indices=[first + int(i) for i in indices]).data

    def _video_file(self, episode: int) -> Path:
        chunk, file, _ = self._video[episode]
        return self.root / self.info["video_path"].format(
            video_key=VIDEO_KEY, chunk_index=chunk, file_index=file
        )

    def video_files(self) -> list[str]:
        """The split's video files, relative to its root, in episode order."""
        seen = dict.fromkeys(
            str(self._video_file(e).relative_to(self.root)) for e in range(self.num_episodes)
        )
        return list(seen)

    def episode_fingerprint(self) -> str:
        """sha256 of what the split holds: its split name, each episode's source index (when
        the sidecar records them) and row count in order, the image shape, where each
        episode's frames sit in its video (file, first timestamp, fps), and every video
        file's size and the sha256 of its first and last 64 KiB. A cache built from the split
        records it, and is refused by a split with another fingerprint, so a collection
        re-rendered or re-converted in place, whose episodes keep their numbering, does not
        pair with its old caches. A re-encode rewrites a video's container header and index,
        which sit at its ends, so the ends stand in for hashing whole videos; the whole-file
        sha256 the collection records for them (:meth:`_recorded_video_digests`), which a
        re-render rewrites, joins them when there is one. Modification times, which a copy
        resets, are left out."""
        if self._fingerprint is not None:  # the split's files do not change under a reader
            return self._fingerprint
        record = {
            "split": self.sidecar.get("split", self.root.name),
            "source_episodes": self.episode_field("source_episode"),
            "lengths": self.episode_lengths,
            "image_shape": self.info["features"][VIDEO_KEY]["shape"],
            # where each episode's frames sit: its video file and first timestamp, and the fps
            "fps": self.fps,
            "video_positions": [list(v) for v in self._video],
            "videos": {f: _file_ends(self.root / f) for f in self.video_files()},
        }
        if recorded := self._recorded_video_digests():  # absent: older fingerprints hold
            record["recorded_video_sha256"] = recorded
        self._fingerprint = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        return self._fingerprint

    def _recorded_video_digests(self) -> dict[str, list[str]]:
        """The sha256 of this split's videos as its collection records them, in
        ``checksums.sha256`` (which a published or fetched collection carries) and in the
        converter's ``outputs`` in ``manifest.json``: per video, the distinct digests the
        records give. Both are written with the videos, so reading them costs nothing; a
        record that agrees with the other (a push adding checksums) changes nothing, and an
        unreadable one counts as absent. Empty for a split outside such a collection."""
        collection = self.root.parent
        wanted = {f"{self.root.name}/{f}" for f in self.video_files()}
        try:
            checksums = read_checksums(collection) if (collection / CHECKSUMS).is_file() else {}
        except (OSError, ValueError):
            checksums = {}
        try:
            manifest = json.loads((collection / "manifest.json").read_text())
            outputs = manifest.get("outputs") if isinstance(manifest, dict) else None
        except (OSError, ValueError):
            outputs = None
        found: dict[str, set[str]] = {}
        for digests in (checksums, outputs):
            if isinstance(digests, dict):
                for rel in wanted & set(digests):
                    found.setdefault(rel, set()).add(str(digests[rel]))
        return {rel: sorted(found[rel]) for rel in sorted(found)}

    def attach_frame_cache(self) -> None:
        """Read frames from the split's frame cache (data/frame_cache.py) from now on."""
        from jepa_agent.data.frame_cache import FrameCache

        self.frame_cache = FrameCache.open(
            self.root, self.episode_lengths, self.episode_fingerprint()
        )

    def attach_feature_cache(self, name: str) -> None:
        """Read the split's feature cache ``name`` (data/feature_cache.py) in place of frames."""
        from jepa_agent.data.feature_cache import FeatureCache

        self.feature_cache = FeatureCache.open(
            self.root, name, self.valid_counts, self.episode_fingerprint()
        )


def _file_ends(path: Path, span: int = 1 << 16) -> list[Any]:
    """A file's size and the sha256 of its first and last ``span`` bytes."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(span)
        f.seek(max(size - span, 0))
        tail = f.read(span)
    return [size, hashlib.sha256(head + tail).hexdigest()]


def _read_tables(root: Path, pattern: str) -> pa.Table:
    tables = [pq.read_table(path) for path in sorted(root.glob(pattern))]
    if not tables:
        raise FileNotFoundError(f"no {pattern} under {root}")
    return pa.concat_tables(tables)


# -- shared writer ------------------------------------------------------------------


@dataclass
class _EpisodeRows:
    """One converted episode: its low-dim rows and its place in the video files."""

    length: int
    from_timestamp: float
    video_file: int
    columns: dict[str, np.ndarray]  # (length, D) float32, or float64 for a replay master
    valid: np.ndarray | None  # (length,) bool
    #: per-frame digests of the episode's verified frames (cube kind); the
    #: parent compares them against the joined video instead of re-decoding
    hashes: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict[str, list]:
    """``min/max/mean/std/count`` of an ``(N, D)`` array over rows."""
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        raise ValueError("no rows to compute statistics over")
    return {
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "count": [len(x)],
    }


class _ImageStats:
    """Per-channel statistics of sampled uint8 frames, in the 0..1 range.

    Frames are folded in as they are sampled, so they never have to be held in
    memory: stacking them peaks ~9 GB on a 1.8M-frame dataset. The result equals
    stacking every frame and reducing it over its frame/height/width axes (std
    with ``ddof=0``) to within float64 rounding.
    """

    def __init__(self) -> None:
        self.frames = 0  # sampled frame count, the stats' ``count``
        self._pixels = 0
        #: running ``[sum, sum of squares, min, max]`` over all sampled pixels
        self._acc: np.ndarray | None = None

    def update(self, frames: np.ndarray) -> None:
        """Fold in one ``(H, W, C)`` frame or an ``(N, H, W, C)`` batch."""
        x = np.asarray(frames, dtype=np.float64)
        if x.ndim == 3:
            x = x[None]
        if not len(x):  # a selection that happens to pick no frame
            return
        pixels = x.reshape(-1, x.shape[-1]) / 255.0
        total, total_sq, low, high = (
            pixels.sum(0),
            (pixels**2).sum(0),
            pixels.min(0),
            pixels.max(0),
        )
        self.frames += len(x)
        self._pixels += len(pixels)
        acc = self._acc
        if acc is None:  # the first batch fixes the channel count
            acc = np.zeros((4, pixels.shape[-1]))
            acc[2], acc[3] = np.inf, -np.inf  # the running min and max rows
        acc[0] += total
        acc[1] += total_sq
        acc[2] = np.minimum(acc[2], low)
        acc[3] = np.maximum(acc[3], high)
        self._acc = acc

    def result(self) -> dict[str, list]:
        """``min/max/mean/std/count`` per channel, as written to stats.json."""
        acc = self._acc
        if acc is None:
            raise ValueError("no frames to compute statistics over")
        mean = acc[0] / self._pixels
        return {
            "min": acc[2].tolist(),
            "max": acc[3].tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(acc[1] / self._pixels - mean**2, 0.0)).tolist(),
            "count": [self.frames],
        }


def _float_dtype(values: np.ndarray) -> type:
    """float64 stays float64 (a simulator replay master); everything else is float32."""
    return np.float64 if values.dtype == np.float64 else np.float32


def _list_column(blocks: list[np.ndarray]) -> pa.Array:
    """``[(L, D), ...]`` float arrays -> one fixed-size-list parquet column."""
    dim = blocks[0].shape[-1]
    dtype = _float_dtype(blocks[0])
    flat = np.concatenate([np.asarray(b, dtype=dtype).reshape(-1) for b in blocks])
    return pa.FixedSizeListArray.from_arrays(pa.array(flat), dim)


def _data_column(blocks: list[np.ndarray]) -> pa.Array:
    """A data-table column; width 1 is a plain scalar, which stock LeRobot
    expects for a ``shape: [1]`` feature."""
    if blocks[0].shape[-1] == 1:
        dtype = _float_dtype(blocks[0])
        return pa.array(np.concatenate([np.asarray(b, dtype).reshape(-1) for b in blocks]))
    return _list_column(blocks)


def _episode_stat_columns(name: str, per_episode: list[np.ndarray]) -> dict[str, pa.Array]:
    """``stats/<name>/{min,max,mean,std,count}`` episodes-table columns (stock
    LeRobot's names), one entry per episode."""
    columns = {}
    for stat, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
        columns[f"stats/{name}/{stat}"] = _list_column([fn(rows, axis=0) for rows in per_episode])
    columns[f"stats/{name}/count"] = pa.FixedSizeListArray.from_arrays(
        pa.array([len(rows) for rows in per_episode], pa.int64()), 1
    )
    return columns


def _scalar_feature(dtype: str, shape: list[int]) -> dict[str, Any]:
    return {"dtype": dtype, "shape": shape, "names": None}


def _prepare_root(out: Path, overwrite: bool) -> None:
    """Make ``out`` an empty output root (one dataset per split goes under it)."""
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists (pass overwrite=True to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True)


def _prepare_split(out: Path) -> None:
    """One split's dataset skeleton: ``data/``, ``meta/`` and ``videos/`` trees."""
    (out / "data" / "chunk-000").mkdir(parents=True)
    (out / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (out / f"videos/{VIDEO_KEY}/chunk-000").mkdir(parents=True)


def _write_dataset(  # one writer shared by both source kinds
    out: Path,
    episodes: list[_EpisodeRows],
    *,
    fps: int,
    task: str,
    image_stats: _ImageStats,
    video: dict[str, Any],
    sidecar: dict[str, Any],
    robot_type: str,
    split_name: str,
) -> None:
    """Everything under one split's ``meta/`` and ``data/``: tables, stats, info, sidecar."""
    names = list(episodes[0].columns)
    has_valid = episodes[0].valid is not None

    stats_rows: dict[str, list[np.ndarray]] = {name: [] for name in names}  # valid rows only
    next_index = 0  # running global row index across every data file, in episode order
    for file_index in sorted({ep.video_file for ep in episodes}):
        file_episodes = [(i, ep) for i, ep in enumerate(episodes) if ep.video_file == file_index]
        blocks: dict[str, list[np.ndarray]] = {name: [] for name in names}
        episode_index, frame_index, index, timestamp = [], [], [], []
        valid: list[np.ndarray] = []
        for i, ep in file_episodes:
            for name in names:
                blocks[name].append(ep.columns[name])
                stats_rows[name].append(
                    ep.columns[name] if ep.valid is None else ep.columns[name][ep.valid]
                )
            episode_index.append(np.full(ep.length, i, dtype=np.int64))
            frame_index.append(np.arange(ep.length, dtype=np.int64))
            index.append(next_index + np.arange(ep.length, dtype=np.int64))
            timestamp.append(np.arange(ep.length, dtype=np.float32) / fps)
            next_index += ep.length
            if has_valid and ep.valid is not None:
                valid.append(ep.valid)
        table = {name: _data_column(blocks[name]) for name in names}
        n_rows = int(np.sum([ep.length for _, ep in file_episodes]))
        table.update(
            {
                "episode_index": pa.array(np.concatenate(episode_index), pa.int64()),
                "frame_index": pa.array(np.concatenate(frame_index), pa.int64()),
                "index": pa.array(np.concatenate(index), pa.int64()),
                "task_index": pa.array(np.zeros(n_rows), pa.int64()),
                "timestamp": pa.array(np.concatenate(timestamp), pa.float32()),
            }
        )
        if has_valid:
            table["valid"] = pa.array(np.concatenate(valid), pa.bool_())
        pq.write_table(pa.table(table), out / f"data/chunk-000/file-{file_index:03d}.parquet")

    rows = []
    dataset_from = 0
    for i, ep in enumerate(episodes):
        rows.append(
            {
                "episode_index": i,
                "data/chunk_index": 0,
                "data/file_index": ep.video_file,
                "dataset_from_index": dataset_from,
                "dataset_to_index": dataset_from + ep.length,
                f"videos/{VIDEO_KEY}/chunk_index": 0,
                f"videos/{VIDEO_KEY}/file_index": ep.video_file,
                f"videos/{VIDEO_KEY}/from_timestamp": ep.from_timestamp,
                f"videos/{VIDEO_KEY}/to_timestamp": ep.from_timestamp + ep.length / fps,
                "tasks": [task],
                "length": ep.length,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )
        dataset_from += ep.length
    episodes_table = pa.Table.from_pylist(rows)
    for name in names:
        per_episode = [
            ep.columns[name] if ep.valid is None else ep.columns[name][ep.valid] for ep in episodes
        ]
        for column, values in _episode_stat_columns(name, per_episode).items():
            episodes_table = episodes_table.append_column(column, values)
    pq.write_table(episodes_table, out / "meta/episodes/chunk-000/file-000.parquet")

    pq.write_table(
        pa.table({"task": pa.array([task], pa.string()), "task_index": pa.array([0], pa.int64())}),
        out / "meta/tasks.parquet",
    )
    stats = {name: _stats(np.concatenate(blocks)) for name, blocks in stats_rows.items()}
    stats[VIDEO_KEY] = image_stats.result()
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=2))

    features: dict[str, Any] = {
        VIDEO_KEY: {
            "dtype": "video",
            "shape": [video["height"], video["width"], 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": fps,
                "video.codec": video["codec"],
                "video.pix_fmt": video["pix_fmt"],
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    }
    for name in names:
        values = episodes[0].columns[name]
        features[name] = _scalar_feature(np.dtype(_float_dtype(values)).name, [values.shape[-1]])
    if has_valid:
        features["valid"] = _scalar_feature("bool", [1])
    for name in ("episode_index", "frame_index", "index", "task_index"):
        features[name] = _scalar_feature("int64", [1])
    features["timestamp"] = _scalar_feature("float32", [1])
    _write_info(
        out,
        fps=fps,
        total_episodes=len(episodes),
        total_frames=next_index,
        features=features,
        robot_type=robot_type,
        splits={split_name: f"0:{len(episodes)}"},  # true for this dataset
    )
    _write_sidecar(out, sidecar)


def _split_order(n: int, train_fraction: float, random_seed: int) -> tuple[list[int], list[int]]:
    """The train and val episode orders, exactly the ``indices`` of the two subsets
    :func:`split_traj_datasets` returns for a dataset of ``n`` episodes: same
    ``int(fraction * n)`` lengths and the same seeded generator, so the written
    order equals the loader-computed one."""
    n_train = int(train_fraction * n)
    # randperm(sum(lengths)) in random_split_traj, with split_traj_datasets' generator
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(random_seed)).tolist()
    return indices[:n_train], indices[n_train:]


def _write_info(
    out: Path,
    *,
    fps: int,
    total_episodes: int,
    total_frames: int,
    features: dict[str, Any],
    robot_type: str,
    splits: dict[str, str],
) -> None:
    (out / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": robot_type,
                "total_episodes": total_episodes,
                "total_frames": total_frames,
                "total_tasks": 1,
                "chunks_size": 1000,
                "fps": fps,
                "splits": splits,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": (
                    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                ),
                "features": features,
                "data_files_size_in_mb": 100,
                "video_files_size_in_mb": 200,
            },
            indent=2,
        )
    )


def _write_sidecar(out: Path, sidecar: dict[str, Any]) -> None:
    (out / "meta" / "jepa_agent.json").write_text(json.dumps(sidecar, indent=2))


def _source_digests(sources: Sequence[Path]) -> dict[str, str]:
    """sha256 of each source file, keyed by its path inside the folder that
    holds them all, so a manifest names no machine's paths."""
    if not sources:
        return {}
    paths = [Path(os.path.abspath(path)) for path in sources]
    root = Path(os.path.commonpath([path.parent for path in paths]))
    return {path.relative_to(root).as_posix(): _sha256(path) for path in paths}


def _write_root_files(out: Path, splits: Sequence[str], sources: list[Path]) -> None:
    """``<out>/manifest.json`` (sha256 of every source read and output file,
    across splits) and ``<out>/README.md`` (the split layout)."""

    def outputs() -> dict[str, str]:
        entries = {}
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.relative_to(out).as_posix() != "manifest.json":
                entries[path.relative_to(out).as_posix()] = _sha256(path)
        return entries

    (out / "README.md").write_text(
        "\n".join(
            [
                f"# {out.name}",
                "",
                "LeRobot v3.0 datasets, one per split:",
                "",
                *(f"- `{split}/`" for split in splits),
                "",
                "Train on `train`, report on `val`.",
                "",
            ]
        )
    )
    manifest = {
        "converter_version": CONVERTER_VERSION,
        "splits": list(splits),
        "sources": _source_digests(sources),
        "outputs": outputs(),  # after the README, so it is covered too
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe(path: Path) -> tuple[str, int, int, str, float]:
    """Stream config of a video file from torchcodec metadata (no decode)."""
    VideoDecoder = video_decoder_cls()

    metadata = VideoDecoder(
        str(path), dimension_order="NHWC", seek_mode="approximate", num_ffmpeg_threads=1
    ).metadata
    assert (
        metadata.width is not None
        and metadata.height is not None
        and metadata.average_fps is not None
    )
    return (
        str(metadata.codec),
        int(metadata.width),
        int(metadata.height),
        str(metadata.pixel_format),
        float(metadata.average_fps),
    )


#: hex characters kept of each frame digest; the kinds only need equality
#: between frames, not the digest itself
_FRAME_DIGEST_CHARS = 16


def _frame_digest(frame: np.ndarray) -> str:
    """Short sha1 of one frame's raw bytes (see ``_FRAME_DIGEST_CHARS``)."""
    return hashlib.sha1(np.ascontiguousarray(frame).tobytes()).hexdigest()[:_FRAME_DIGEST_CHARS]


def _decode_video(
    path: Path, sample_stride: int | None = None, image_stats: _ImageStats | None = None
) -> tuple[list[str], list[float]]:
    """Hash and timestamp of every decoded frame (exact seek).

    ``sample_stride`` also folds every stride-th decoded frame into
    ``image_stats`` for the image statistics; the hash is a short sha1 over the
    raw frame bytes, as only frame equality matters, not the digest.
    """
    VideoDecoder = video_decoder_cls()

    decoder = VideoDecoder(
        str(path), dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=1
    )
    n = decoder.metadata.num_frames
    assert n is not None  # a video with no frames cannot be verified
    hashes, pts = [], []
    for start in range(0, n, 512):
        batch = decoder.get_frames_in_range(start, min(n, start + 512))
        frames = batch.data.numpy()
        hashes += [_frame_digest(f) for f in frames]
        pts += batch.pts_seconds.tolist()
        if sample_stride is not None and image_stats is not None:
            image_stats.update(frames[(np.arange(start, start + len(frames)) % sample_stride == 0)])
    return hashes, pts


# -- converter: mp4 kind (PushT family) ----------------------------------------------


def convert_mp4(
    src: str | Path,
    out: str | Path,
    *,
    subsets: Sequence[str] | None = None,
    extra_files: Sequence[str] = EXTRA_FILES,
    task: str = "",
    robot_type: str = "unknown",
    source: str | None = None,
    license: str | None = None,
    chunk_cap_bytes: int = MP4_CHUNK_CAP,
    stats_frame_stride: int = STATS_FRAME_STRIDE,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a PushT-family dataset (per-episode mp4s) to the LeRobot v3.0 layout.

    One output dataset per source subset folder, under the same name (``train``,
    ``val``, ``val_T_blur``, ...): each is a complete v3.0 dataset, so any tool
    that loads it sees only that split. Episode mp4s are stream-copied into
    files of at most ``chunk_cap_bytes`` with timestamps snapped to the frame
    grid, and every decoded frame is verified bit-identical to its source. The
    episode numbering must cover exactly ``0..N-1`` of each subset's low-dim
    episodes. Video frames beyond an episode's seq_length keep their row with
    ``valid=False`` and zeroed low-dim. Only per-subset files named in
    ``extra_files`` (default: ``plan_targets.pkl``) are copied unchanged to the
    split's ``meta/jepa_agent/``. ``shapes.pkl`` is read into the episode field.
    """
    src, out = Path(src), Path(out)
    _prepare_root(out, overwrite)
    if subsets is None:
        subsets = sorted(d.name for d in src.iterdir() if (d / "states.pth").is_file())
    if not subsets:
        raise FileNotFoundError(f"no <subset>/states.pth under {src}")
    subsets = list(subsets)

    lowdim: dict[str, dict[str, Any]] = {}
    sources: list[Path] = []
    for subset in subsets:
        lowdim[subset] = {"columns": {}}
        for file, column in PUSHT_COLUMNS.items():
            path = src / subset / file
            lowdim[subset]["columns"][column] = torch.load(path, weights_only=True).float().numpy()
            sources.append(path)
        seq_path = src / subset / "seq_lengths.pkl"
        with open(seq_path, "rb") as f:
            lowdim[subset]["lengths"] = [int(t) for t in pickle.load(f)]
        sources.append(seq_path)
        shapes_path = src / subset / "shapes.pkl"
        if shapes_path.is_file():
            with open(shapes_path, "rb") as f:
                lowdim[subset]["shapes"] = list(pickle.load(f))
            sources.append(shapes_path)

    ffmpeg = _ffmpeg_exe()
    summary: dict[str, Any] = {"kind": "mp4", "splits": {}}
    for subset in subsets:
        files = sorted(
            (src / subset / "obses").glob("episode_*.mp4"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if not files:
            raise FileNotFoundError(f"no episode_*.mp4 under {src / subset / 'obses'}")
        numbers = [int(p.stem.split("_")[1]) for p in files]
        # refuse missing, extra or gapped numbering: rows join the low-dim tables by it
        expected = list(range(len(lowdim[subset]["lengths"])))
        if numbers != expected:
            raise ValueError(
                f"{src / subset / 'obses'}: episode numbering {numbers} does not cover "
                f"exactly 0..{len(expected) - 1} of the {len(expected)} low-dim episodes"
            )
        entries = [(number, path) for number, path in zip(numbers, files, strict=True)]
        sources += [path for _, path in entries]

        configs = {_probe(path) for _, path in entries}
        if len(configs) != 1:
            raise ValueError(f"refusing: source streams differ ({len(configs)} configs)")
        codec, width, height, pix_fmt, probed_fps = configs.pop()
        fps = round(probed_fps)
        if abs(probed_fps - fps) > 1e-6:
            raise ValueError(f"source frame rate {probed_fps} is not an exact integer")

        jobs: list[list[tuple[int, Path]]]
        current: list[tuple[int, Path]] = []
        jobs, size = [], 0
        for entry in entries:
            entry_size = entry[1].stat().st_size
            if current and size + entry_size > chunk_cap_bytes:
                jobs.append(current)
                current, size = [], 0
            current.append(entry)
            size += entry_size
        jobs.append(current)

        split_out = out / subset
        _prepare_split(split_out)
        video_dir = split_out / f"videos/{VIDEO_KEY}/chunk-000"
        records: list[dict[str, Any]] = []  # one per episode, in episode order
        image_stats = _ImageStats()
        for chunk_index, members in enumerate(jobs):
            video_path = video_dir / f"file-{chunk_index:03d}.mp4"
            _join_mp4s(ffmpeg, [path for _, path in members], video_path, fps)
            joined_hashes, joined_pts = _decode_video(video_path, stats_frame_stride, image_stats)
            if _probe(video_path)[4] != fps:
                raise RuntimeError(
                    f"{video_path}: joined video does not report the exact fps {fps}"
                )
            for i, p in enumerate(joined_pts):
                if abs(p - i / fps) > 1e-6:
                    raise RuntimeError(
                        f"{video_path}: frame {i} timestamp {p} is off the 1/{fps}s grid"
                    )
            reference, counts, from_ts, offset = [], [], [], 0
            for _, path in members:
                member_hashes, _ = _decode_video(path)
                reference += member_hashes
                counts.append(len(member_hashes))
                from_ts.append(joined_pts[offset])
                offset += len(member_hashes)
            if joined_hashes != reference:
                raise RuntimeError(
                    f"{video_path}: joined video does not decode to the source frames"
                )
            for (source_episode, _), n, start in zip(members, counts, from_ts, strict=True):
                records.append(
                    {
                        "source_episode": source_episode,
                        "n_frames": n,
                        "from_timestamp": start,
                        "video_file": chunk_index,
                    }
                )

        episodes: list[_EpisodeRows] = []
        for record in records:
            columns_lowdim = lowdim[subset]["columns"]
            t = lowdim[subset]["lengths"][record["source_episode"]]
            t_max = min(values.shape[1] for values in columns_lowdim.values())
            n = record["n_frames"]  # every stored video frame gets a row
            if n < t or t_max < t:  # the frames kind and the legacy loaders refuse it too
                raise ValueError(
                    f"episode {subset}#{record['source_episode']}: {n} video frames and"
                    f" {t_max} recorded rows, shorter than its seq_length {t}"
                )
            keep = t  # video frames past seq_length keep their rows as padding
            if n != t:
                log.warning(
                    "episode %s#%d: %d video frames but %d seq_length rows (t_max %d);"
                    " writing %d rows, %d valid",
                    subset,
                    record["source_episode"],
                    n,
                    t,
                    t_max,
                    n,
                    keep,
                )
            columns = {}
            for name, values in columns_lowdim.items():
                block = np.zeros((n, values.shape[-1]), dtype=np.float32)
                block[:keep] = values[record["source_episode"], :keep]
                columns[name] = block
            valid = np.zeros(n, dtype=bool)
            valid[:keep] = True
            episodes.append(
                _EpisodeRows(n, record["from_timestamp"], record["video_file"], columns, valid)
            )

        _copy_subset_extras(src, split_out, subset, sources, extra_files)
        sidecar = {
            "source": source
            or f"{src}: episode mp4s stream-copied (timestamps snapped to the frame grid)",
            "license": license,
            "split": subset,
            "parent": out.resolve().name,
            "converter_version": CONVERTER_VERSION,
            "episodes": [
                {
                    "source_episode": r["source_episode"],
                    **(
                        {"shape": lowdim[subset]["shapes"][r["source_episode"]]}
                        if "shapes" in lowdim[subset]
                        else {}
                    ),
                }
                for r in records
            ],
        }
        _write_dataset(
            split_out,
            episodes,
            fps=fps,
            task=task,
            image_stats=image_stats,
            video={"codec": codec, "pix_fmt": pix_fmt, "width": width, "height": height},
            sidecar=sidecar,
            robot_type=robot_type,
            split_name=subset,
        )
        summary["splits"][subset] = {
            "episodes": len(episodes),
            "frames": sum(ep.length for ep in episodes),
            "video_files": len(jobs),
        }
        summary.update(fps=fps, codec=codec, pix_fmt=pix_fmt)

    _write_root_files(out, subsets, sources)
    return summary


def _join_mp4s(ffmpeg: str, members: list[Path], dst: Path, fps: int) -> None:
    """Stream-copy episode mp4s into one file, timestamps snapped to the frame grid."""
    slot = f"(TB*{fps})"
    bsf = f"setts=pts=round(PTS*{slot})/{slot}:dts=round(DTS*{slot})/{slot}:duration=1/{slot}"
    with tempfile.TemporaryDirectory() as tmp:
        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(f"file '{m.resolve()}'\n" for m in members))
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "warning",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(lst),
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-bsf:v",
                bsf,
                "-movflags",
                "+faststart",
                str(dst),
            ],
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed joining {dst.name}: {proc.stderr[:500]}")


def _copy_subset_extras(
    src: Path, split_out: Path, subset: str, sources: list[Path], extra_files: Sequence[str]
) -> None:
    """Copy only explicitly selected per-subset files the converter does not read."""
    known = {*PUSHT_LOWDIM_FILES, "seq_lengths.pkl", "shapes.pkl"}
    for path in sorted((src / subset).iterdir()):
        if path.name in extra_files and path.name not in known and path.is_file():
            dst = split_out / "meta" / "jepa_agent" / path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            sources.append(path)


# -- converter: frames kind (point maze, two room) --------------------------------------


def convert_frames(
    src: str | Path,
    out: str | Path,
    *,
    fps: int = DEFAULT_FPS,
    round_float: bool = False,
    keyframe_interval: int = KEYFRAME_INTERVAL,
    preset: str = "veryslow",
    task: str = "",
    robot_type: str = "unknown",
    source: str | None = None,
    license: str | None = None,
    stats_frame_stride: int = STATS_FRAME_STRIDE,
    split_ratio: float = DEFAULT_SPLIT_RATIO,
    split_seed: int = DEFAULT_SPLIT_SEED,
    splits: Mapping[str, Sequence[int]] | None = None,
    overwrite: bool = False,
    extras: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a raw ``.pth`` dataset (point-maze / two-room layout) to LeRobot v3.0.

    Without ``splits`` the source has no split, so membership is computed
    exactly as ``split_traj_datasets`` on the full dataset for ``split_ratio``
    and ``split_seed``, and written as one complete ``train/`` and one complete
    ``val/`` dataset, episodes in the order that split's subsets list them (each
    keeps its ``source_episode``). ``splits`` names the split datasets and their
    source episodes instead (a collection's named regimes). Frames are re-encoded
    losslessly (``libx264rgb -qp 0``) with a keyframe every ``keyframe_interval``
    frames and at every episode start; every decoded frame is verified against
    its source. Every stored source frame gets a row; rows past the recorded
    states/actions (or past ``seq_lengths`` when present) carry zeros and
    ``valid=False``. The ``obses`` files must cover exactly
    ``episode_000..N-1`` of the low-dim episodes. Float frames are accepted
    only as exact 0..255 integers, or rounded with ``round_float``.
    ``extras`` are text files written at the collection's root (a collector's
    reports) before its ``manifest.json``, so the manifest covers them.
    """
    src, out = Path(src), Path(out)
    _prepare_root(out, overwrite)
    states_t = torch.load(src / "states.pth", weights_only=True)
    # a float64 state is a simulator replay master (DMC): keep it exact
    states = (states_t if states_t.dtype == torch.float64 else states_t.float()).numpy()
    actions = torch.load(src / "actions.pth", weights_only=True).float().numpy()
    sources = [src / "states.pth", src / "actions.pth"]
    manifest_path = src / "manifest.json"
    source_manifest = None
    if manifest_path.is_file():  # a collector's conventions (DMC), carried into the sidecar
        source_manifest = json.loads(manifest_path.read_text())
        sources.append(manifest_path)

    lengths_path = src / "seq_lengths.pth"
    seq: list[int] | None = None
    if lengths_path.is_file():
        seq_tensor = torch.load(lengths_path, weights_only=True)
        seq = [
            int(x) for x in (seq_tensor.tolist() if hasattr(seq_tensor, "tolist") else seq_tensor)
        ]
        sources.append(lengths_path)
    layouts: dict[str, np.ndarray] = {}
    for file, column in EXTRA_COLUMNS.items():
        if (src / file).is_file():
            values = torch.load(src / file, weights_only=True).float().numpy()
            layouts[column] = values[..., None] if values.ndim == 2 else values  # (E, T) rewards
            sources.append(src / file)

    num_episodes = len(seq) if seq is not None else states.shape[0]
    if states.shape[0] != num_episodes or actions.shape[0] != num_episodes:
        raise ValueError(
            f"{src}: {num_episodes} episodes but states {states.shape} and actions {actions.shape}"
        )
    for column, values in layouts.items():
        if values.shape[0] != num_episodes:
            raise ValueError(
                f"{src}: layout {column} has {values.shape[0]} episodes, not {num_episodes}"
            )
    t_sa = states.shape[1]  # rows of state/action per episode; frames beyond pad
    obs_files = sorted(
        (src / "obses").glob("episode_*.pth"), key=lambda p: int(p.stem.split("_")[1])
    )
    numbers = [int(p.stem.split("_")[1]) for p in obs_files]
    # refuse missing, gapped or extra files: frames are found by episode number
    if numbers != list(range(num_episodes)):
        raise ValueError(
            f"{src}/obses: episode numbering {numbers} does not cover exactly "
            f"0..{num_episodes - 1} of the {num_episodes} low-dim episodes"
        )
    obs_by_episode = dict(zip(numbers, obs_files, strict=True))
    sources += obs_files

    def frames_of(episode: int) -> np.ndarray:
        return _load_pth_frames(obs_by_episode[episode], round_float)

    first = frames_of(0)
    height, width = int(first.shape[1]), int(first.shape[2])
    # every stored source frame gets a row; rows past the recorded low-dim extent
    # (seq_lengths when present, else the state/action rows) are valid=False
    lengths = [len(frames_of(e)) for e in range(num_episodes)]
    if seq is not None:
        for e in range(num_episodes):
            if lengths[e] < seq[e]:
                raise ValueError(f"{obs_files[e]}: {lengths[e]} frames < seq_length {seq[e]}")
    valid_counts = [
        min(seq[e] if seq is not None else t_sa, t_sa, lengths[e]) for e in range(num_episodes)
    ]

    # the order the legacy split's subsets list them, not ascending source index
    if splits is None:
        split_order = dict(
            zip(("train", "val"), _split_order(num_episodes, split_ratio, split_seed), strict=True)
        )
    else:
        split_order = {name: [int(e) for e in ids] for name, ids in splits.items()}
        given = [e for ids in split_order.values() for e in ids]
        if len(set(given)) != len(given) or not set(given) <= set(range(num_episodes)):
            raise ValueError(f"{src}: the given splits overlap or name unknown episodes")
    summary: dict[str, Any] = {
        "kind": "frames",
        "episodes": num_episodes,
        "frames": int(sum(lengths)),
        "padded_rows": int(sum(lengths) - sum(valid_counts)),
        "fps": fps,
        "codec": "h264",
        "pix_fmt": "rgb24",
        "splits": {},
    }
    for split, episode_indices in split_order.items():
        if not episode_indices:
            raise ValueError(
                f"{src}: split {split!r} is empty (split_ratio={split_ratio} leaves it "
                f"no episodes of {num_episodes})"
            )
        split_out = out / split
        _prepare_split(split_out)
        video_path = split_out / f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4"
        image_stats = _ImageStats()
        from_ts = _encode_episodes(
            video_path,
            episode_indices,
            lengths,
            frames_of,
            width=width,
            height=height,
            fps=fps,
            keyframe_interval=keyframe_interval,
            preset=preset,
            stats_frame_stride=stats_frame_stride,
            image_stats=image_stats,
        )

        episodes: list[_EpisodeRows] = []
        for i, e in enumerate(episode_indices):
            keep = valid_counts[e]
            columns = {}
            for name, values in (
                ("observation.state", states),
                ("action", actions),
                *layouts.items(),
            ):
                block = np.zeros((lengths[e], values.shape[-1]), dtype=_float_dtype(values))
                block[:keep] = values[e, :keep]
                columns[name] = block
            valid = np.zeros(lengths[e], dtype=bool)
            valid[:keep] = True
            episodes.append(_EpisodeRows(lengths[e], from_ts[i], 0, columns, valid))

        sidecar = {
            "source": source
            or f"{src}: raw frames "
            + ("rounded to 8-bit, then re-encoded" if round_float else "re-encoded lossless")
            + " (libx264rgb qp 0)",
            "license": license,
            "round_float": round_float,
            "split": split,
            "parent": out.resolve().name,
            "split_rule": (
                {"ratio": split_ratio, "seed": split_seed, "source_episodes": num_episodes}
                if splits is None
                else {"given": list(split_order), "source_episodes": num_episodes}
            ),
            "converter_version": CONVERTER_VERSION,
            "episodes": [{"source_episode": e} for e in episode_indices],
        }
        if source_manifest is not None:
            sidecar["source_manifest"] = source_manifest
        _write_dataset(
            split_out,
            episodes,
            fps=fps,
            task=task,
            image_stats=image_stats,
            video={"codec": "h264", "pix_fmt": "rgb24", "width": width, "height": height},
            sidecar=sidecar,
            robot_type=robot_type,
            split_name=split,
        )
        summary["splits"][split] = {
            "episodes": len(episodes),
            "frames": sum(ep.length for ep in episodes),
        }

    for name, text in (extras or {}).items():  # reports, listed in the manifest's outputs
        (out / name).write_text(text)
    _write_root_files(out, list(split_order), sources)
    return summary


def collection_out(out: str | Path) -> Path:
    """``out`` as an absolute path with no ``.`` or ``..``: the folders written beside a
    collection are named from its parent and name, which ``.`` (an empty name) or ``x/..``
    would get wrong. A filesystem root, with no parent to hold them, is refused."""
    path = Path(os.path.abspath(out))
    if path.parent == path:
        raise ValueError(f"{out} is a filesystem root; a collection needs a folder of its own")
    if path.is_symlink():  # replacing it would replace the link, not the folder it names
        raise ValueError(f"{out} is a symbolic link; pass the folder it points to")
    return path


def staging_path(out: str | Path) -> Path:
    """The raw staging folder a collector fills beside ``out`` and :func:`convert_staged`
    removes (an existing one, left by an interrupted run, is removed first)."""
    out = collection_out(out)
    return out.parent / f".{out.name}.raw"


def converting_path(out: str | Path) -> Path:
    """The temporary folder :func:`convert_staged` converts into beside ``out`` (an
    existing one, left by an interrupted run, is removed first)."""
    out = collection_out(out)
    return out.parent / f".{out.name}.converting"


def convert_staged(staging: Path, out: Path, **kwargs: Any) -> dict[str, Any]:
    """Convert a collector's raw staging folder into ``out`` (frames kind), then
    remove the staging folder. The conversion is written beside ``out`` and swapped
    in only once complete (:func:`replace_dir`), so ``out`` never holds a partial
    collection and a failed swap keeps the old one. The caller must hold
    ``lock_beside(out)`` from before staging checks until this function returns."""
    staging, out = Path(staging), collection_out(out)
    tmp = converting_path(out)
    if tmp.exists():  # left by an interrupted run
        shutil.rmtree(tmp)
    summary = convert_frames(staging, tmp / out.name, **kwargs)  # the parent keeps its name
    # decoders of a replaced collection's videos, also when the caller removed it first
    forget_videos(out)
    replace_dir(tmp / out.name, out)
    tmp.rmdir()
    shutil.rmtree(staging)
    return summary


def replace_dir(new: Path, out: Path) -> None:
    """Rename ``new`` to ``out``. An existing ``out`` is moved aside first and removed
    only once ``new`` is in place; if that rename fails, it is put back. A process killed
    in between leaves it in ``.<name>.old-*``, which :func:`recover_replaced` restores.
    That folder is made under the umask, as ``out`` is, so whoever may write ``out`` may
    recover it."""
    if not out.exists():
        new.rename(out)
        return
    holder = out.with_name(f".{out.name}.old-{uuid.uuid4().hex}")
    holder.mkdir()  # 0o777 under the umask, unlike tempfile.mkdtemp's 0o700
    old = holder / out.name
    out.rename(old)
    try:
        new.rename(out)
    except BaseException:
        old.rename(out)
        old.parent.rmdir()  # empty again: no stray folder beside out
        raise
    shutil.rmtree(old.parent, ignore_errors=True)


def recover_replaced(out: Path) -> None:
    """Clean up after :func:`replace_dir` calls on ``out`` killed partway: put back the
    old copy of a swap killed between moving it aside and moving the new one in, then
    remove the old copies left behind. Call it holding the lock of whatever writes
    ``out``, so no swap is running."""
    pattern = f".{glob.escape(out.name)}.old-*"
    olds = sorted(out.parent.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not out.exists():
        for parent in reversed(olds):  # the newest old copy was the last one in place
            if (parent / out.name).is_dir():
                (parent / out.name).rename(out)
                log.warning("put back %s, which an interrupted replace left in %s", out, parent)
                break
    for parent in olds:
        shutil.rmtree(parent, ignore_errors=True)


#: the cube source, opened once per worker process (never used in the parent)
_CUBE_H5: dict[Path, Any] = {}


def _cube_h5(src: Path) -> Any:
    """This process's handle on the cube source (blosc pixels need ``hdf5plugin``)."""
    import h5py
    import hdf5plugin  # noqa: F401

    if src not in _CUBE_H5:
        _CUBE_H5[src] = h5py.File(src, "r")
    return _CUBE_H5[src]


def _cube_episode(job: tuple[Path, Path, int, int, int, str]) -> _EpisodeRows:
    """Read one episode in the worker; pixels never pass through the process queue."""
    from jepa_agent.data.envs.ogbench.cube_convert import LOWDIM_KEYS, PROPRIO_H5_KEYS, _episodes

    src, dst, source_episode, file_index, fps, preset = job
    f = _cube_h5(src)
    # Dataset slicing in the existing iterator reads only this episode's rows.
    ep = next(_episodes(f, {k: f[k] for k in LOWDIM_KEYS + PROPRIO_H5_KEYS}, [source_episode]))
    frames = ep.frames.numpy()
    length, height, width, _ = frames.shape
    timestamps = _encode_episodes(
        dst,
        [0],
        [length],
        lambda _: frames,
        width=width,
        height=height,
        fps=fps,
        keyframe_interval=KEYFRAME_INTERVAL,
        preset=preset,
    )
    assert ep.proprio is not None
    keep = min(length, len(ep.actions), len(ep.states), len(ep.proprio))
    valid = np.arange(length) < keep
    columns = {}
    for name, values in (
        ("observation.state", ep.states),
        ("action", ep.actions),
        ("observation.proprio", ep.proprio),
    ):
        # the state is the simulator replay master: a float64 qpos/qvel stays exact
        dtype = _float_dtype(values.numpy()) if name == "observation.state" else np.float32
        block: np.ndarray = np.zeros((length, values.shape[-1]), dtype=dtype)
        block[:keep] = values[:keep].numpy()
        columns[name] = block
    # _encode_episodes verified the segment decodes to these frames, so their
    # digests stand in for the segment's: the parent never re-decodes a member.
    hashes = [_frame_digest(f) for f in frames]
    return _EpisodeRows(length, timestamps[0], file_index, columns, valid, hashes)


def _cube_rows(
    pool: ProcessPoolExecutor, jobs: Sequence[tuple[Path, Path, int, int, int, str]], window: int
) -> Iterator[_EpisodeRows]:
    """``pool.map`` with at most ``window`` episodes in flight, in submission order.

    ``Executor.map`` submits every task up front, so every job's future — and
    every result finished while the caller is still joining earlier files —
    stays in the parent for the whole run. The window keeps that, and the
    queued work, O(window).
    """
    pending = iter(jobs)
    inflight: deque[Future[_EpisodeRows]] = deque()
    while True:
        while len(inflight) < window:
            try:
                inflight.append(pool.submit(_cube_episode, next(pending)))
            except StopIteration:
                break
        if not inflight:
            return
        yield inflight.popleft().result()


def _join_cube_episodes(
    dest: Path,
    members: list[Path],
    group: list[_EpisodeRows],
    file_index: int,
    fps: int,
    image_stats: _ImageStats,
    stats_frame_stride: int = STATS_FRAME_STRIDE,
) -> None:
    """Join verified lossless segments and verify every final frame and timestamp.

    Every stride-th frame of the joined file is folded into ``image_stats``,
    matching the mp4 kind's statistics over its joined videos. The segments'
    frames arrive as per-frame digests from the workers (each verified against
    its raw frames there), so this decodes only the joined file.
    """
    path = dest / f"videos/{VIDEO_KEY}/chunk-000/file-{file_index:03d}.mp4"
    _join_mp4s(_ffmpeg_exe(), members, path, fps)
    if path.stat().st_size > CUBE_VIDEO_CAP:
        raise ValueError(f"{path}: joined video exceeds 200 MiB")
    hashes, pts = _decode_video(path, stats_frame_stride, image_stats)
    reference = []
    offset = 0
    for rows in group:
        reference.extend(rows.hashes)
        rows.video_file = file_index
        rows.from_timestamp = offset / fps
        offset += rows.length
    if hashes != reference or len(hashes) != offset:
        raise RuntimeError(f"{path}: joined frames differ from verified segments")
    if _probe(path)[4] != fps or any(abs(p - i / fps) > 1e-6 for i, p in enumerate(pts)):
        raise RuntimeError(f"{path}: joined timestamps are off the frame grid")
    for member, rows in zip(members, group, strict=True):
        member.unlink()
        rows.hashes = []  # only needed to verify this file


def convert_ogbench_cube(
    src: Path,
    out: Path,
    *,
    n_episodes: int | None = None,
    workers: int = 1,
    val_fraction: float = 0.1,
    split_seed: int = 42,
    splits: Mapping[str, Sequence[int]] | None = None,
    fps: int = DEFAULT_FPS,
    preset: str = "veryslow",
    chunk_cap_bytes: int = MP4_CHUNK_CAP,
    stats_frame_stride: int = STATS_FRAME_STRIDE,
    source: str | None = None,
    license: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert LeWM Cube through its collection iterator, with parallel lossless encoding.

    Without ``splits``, ``val_fraction`` of the first ``n_episodes`` episodes
    (a fixed permutation under ``split_seed``) become ``val`` and the rest
    ``train``. ``splits`` names the split datasets and their source episodes
    instead, in the given order (for example a paper's fixed subsets); splits
    may share episodes. Each worker reads its own episodes from the source
    (frames never cross the process boundary) and the parent keeps at most
    ``2 * workers`` episodes in flight, so its memory does not grow with the
    episode count.
    """
    import h5py

    from jepa_agent.data.envs.ogbench.cube_convert import split_episodes
    from jepa_agent.envs.ogbench.state import CUBE_PROPRIO_KEYS

    if workers < 1 or (n_episodes is not None and n_episodes < 1) or fps < 1:
        raise ValueError("workers, n_episodes and fps must be positive")
    with h5py.File(src, "r") as f:
        total = len(f["ep_offset"])
        height, width = f["pixels"].shape[1:3]
    if splits is None:
        n = min(n_episodes or total, total)
        train, val = split_episodes(n, val_fraction, split_seed)
        named = {"train": train, "val": val}
        split_rule: dict[str, Any] = {
            "val_fraction": val_fraction,
            "seed": split_seed,
            "source_episodes": n,
        }
    else:
        if n_episodes is not None:
            raise ValueError("pass either splits or n_episodes")
        named = {name: [int(e) for e in ids] for name, ids in splits.items()}
        for name, ids in named.items():
            if not name or name in (".", "..") or Path(name).name != name:
                raise ValueError(f"split name {name!r} must be one plain folder name")
            if len(set(ids)) != len(ids) or not set(ids) <= set(range(total)):
                raise ValueError(f"split {name!r} repeats or names unknown source episodes")
        n = total
        split_rule = {"given": list(named), "source_episodes": total}
    if not named or not all(named.values()):
        raise ValueError("a split is empty")
    _prepare_root(out, overwrite)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for split, ids in named.items():
            dest = out / split
            _prepare_split(dest)
            episodes = []
            image_stats = _ImageStats()
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                jobs = [
                    (src, Path(tmp) / f"episode-{i}.mp4", e, i, fps, preset)
                    for i, e in enumerate(ids)
                ]
                members: list[Path] = []
                group: list[_EpisodeRows] = []
                video_bytes = data_bytes = 0
                file_index = 0

                try:
                    for job, rows in zip(jobs, _cube_rows(pool, jobs, 2 * workers), strict=True):
                        segment = job[1]
                        size = segment.stat().st_size
                        # Budget for uncompressed columns, list offsets, scalars and
                        # parquet overhead; data shares the video's episode grouping.
                        data_size = (
                            2 * sum(column.nbytes for column in rows.columns.values())
                            + rows.length * 128
                            + 65_536
                        )
                        if size > chunk_cap_bytes or data_size > CUBE_DATA_PACK_CAP:
                            raise ValueError("one cube episode exceeds the file size budget")
                        if members and (
                            video_bytes + size > chunk_cap_bytes
                            or data_bytes + data_size > CUBE_DATA_PACK_CAP
                        ):
                            _join_cube_episodes(
                                dest,
                                members,
                                group,
                                file_index,
                                fps,
                                image_stats,
                                stats_frame_stride,
                            )
                            file_index += 1
                            members, group = [], []
                            video_bytes = data_bytes = 0
                        members.append(segment)
                        group.append(rows)
                        episodes.append(rows)
                        video_bytes += size
                        data_bytes += data_size
                    _join_cube_episodes(
                        dest, members, group, file_index, fps, image_stats, stats_frame_stride
                    )
                except BaseException:
                    # Workers still hold open segment writes in this temporary
                    # directory: cancel the work still queued and wait for the
                    # running ones before the cleanup removes it out from under
                    # them, so the original error surfaces, not a cleanup one.
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
            _write_dataset(
                dest,
                episodes,
                fps=fps,
                task="ogbench_cube_single",
                image_stats=image_stats,
                video={"codec": "h264", "pix_fmt": "rgb24", "width": width, "height": height},
                robot_type="ogbench_cube_single",
                split_name=split,
                sidecar={
                    "source": source or str(src),
                    "license": license,
                    "split": split,
                    "parent": out.resolve().name,
                    "converter_version": CONVERTER_VERSION,
                    "action_boundary": "zero",
                    "split_rule": split_rule,
                    "episodes": [{"source_episode": e} for e in ids],
                },
            )
            for data_path in (dest / "data").rglob("*.parquet"):
                if data_path.stat().st_size > CUBE_DATA_CAP:
                    raise ValueError(f"{data_path}: data file exceeds 100 MiB")
            info_path = dest / "meta/info.json"
            info = json.loads(info_path.read_text())
            info["features"]["observation.state"]["names"] = [
                *[f"qpos_{i}" for i in range(21)],
                *[f"qvel_{i}" for i in range(20)],
            ]
            info["features"]["observation.proprio"]["names"] = [
                f"{key}_{i}"
                for key, dim in zip(CUBE_PROPRIO_KEYS, (3, 1, 1, 1, 1, 6, 6), strict=True)
                for i in range(dim)
            ]
            info_path.write_text(json.dumps(info, indent=2))
    # The streaming hash visits the 102 GB source exactly once, after all workers finish.
    _write_root_files(out, list(named), [src])
    return {"kind": "ogbench-cube", "episodes": n, "splits": {k: len(v) for k, v in named.items()}}


def _encode_episodes(
    video_path: Path,
    episode_indices: Sequence[int],
    lengths: list[int],
    frames_of: Callable[[int], np.ndarray],
    *,
    width: int,
    height: int,
    fps: int,
    keyframe_interval: int,
    preset: str,
    stats_frame_stride: int = STATS_FRAME_STRIDE,
    image_stats: _ImageStats | None = None,
) -> list[float]:
    """Encode the given episodes losslessly into one video and verify the decode.

    Returns the per-episode ``from_timestamp`` (in ``episode_indices`` order);
    when ``image_stats`` is given, every stride-th frame is folded into it along
    the way.
    """
    episode_indices = list(episode_indices)
    offsets = np.concatenate([[0], np.cumsum([lengths[e] for e in episode_indices])]).astype(int)
    starts = ",".join(f"{o / fps:.6f}" for o in offsets[:-1])
    encode = subprocess.Popen(
        [
            _ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264rgb",
            "-qp",
            "0",
            "-preset",
            preset,
            "-g",
            str(keyframe_interval),
            "-force_key_frames",
            starts,
            "-pix_fmt",
            "rgb24",
            "-movflags",
            "+faststart",
            str(video_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert encode.stdin is not None
    for e in episode_indices:
        frames = frames_of(e)
        assert len(frames) == lengths[e]  # lengths[] counts every stored frame
        encode.stdin.write(frames.tobytes())
    encode.stdin.close()
    stderr = encode.stderr.read().decode(errors="replace") if encode.stderr is not None else ""
    if encode.wait() != 0:
        raise RuntimeError(f"ffmpeg failed encoding {video_path}: {stderr[:500]}")

    # verify every decoded frame against the raw tensors
    VideoDecoder = video_decoder_cls()

    decoder = VideoDecoder(
        str(video_path), dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=1
    )
    if decoder.metadata.num_frames != offsets[-1]:
        raise RuntimeError(
            f"{video_path}: {decoder.metadata.num_frames} frames, expected {offsets[-1]}"
        )
    if _probe(video_path)[4] != fps:
        raise RuntimeError(f"{video_path}: video does not report the exact fps {fps}")
    from_ts: list[float] = []
    for i, e in enumerate(episode_indices):
        batch = decoder.get_frames_in_range(offsets[i], offsets[i + 1])
        frames = batch.data.numpy()
        if not np.array_equal(frames, frames_of(e)[: lengths[e]]):
            raise RuntimeError(f"{video_path}: episode {e} does not decode to the source frames")
        from_ts.append(float(batch.pts_seconds[0]))
        if abs(from_ts[-1] - offsets[i] / fps) > 1e-6:
            raise RuntimeError(f"{video_path}: episode {e} starts off the 1/{fps}s grid")
        if image_stats is not None:
            image_stats.update(
                frames[(np.arange(offsets[i], offsets[i + 1]) % stats_frame_stride == 0)]
            )
    return from_ts


def _load_pth_frames(path: Path, round_float: bool) -> np.ndarray:
    """One episode's raw frames as uint8 ``(T, H, W, 3)``.

    Float frames are accepted only as exact 0..255 integers (the wall data), or
    rounded to the nearest level with ``round_float``.
    """
    x = torch.load(path, map_location="cpu", weights_only=True)
    x = x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if x.dtype != np.uint8:
        if x.size and (x.min() < 0 or x.max() > 255):
            raise ValueError(f"{path}: frames are {x.dtype} with values outside 0..255")
        if not np.all(x == np.round(x)) and not round_float:
            raise ValueError(f"{path}: non-integer float frames; pass round_float=True to quantize")
        x = np.round(x).astype(np.uint8)
    if x.ndim != 4 or x.shape[-1] != 3:
        if x.ndim == 4 and x.shape[1] == 3:  # CHW on disk (the wall layout)
            x = x.transpose(0, 2, 3, 1)
        else:
            raise ValueError(f"{path}: frames are {x.shape}, expected (T, H, W, 3) or (T, 3, H, W)")
    return np.ascontiguousarray(x)


# -- CLI ------------------------------------------------------------------------------


def _parse_splits(specs: Sequence[str]) -> dict[str, list[int]]:
    """``NAME=LO:HI`` strings -> {name: list(range(LO, HI))}, in the given order."""
    splits: dict[str, list[int]] = {}
    for spec in specs:
        name, _, span = spec.partition("=")
        lo, _, hi = span.partition(":")
        if not name or name in splits or not lo.isdigit() or not hi.isdigit():
            raise ValueError(f"--split {spec!r}: expected a new NAME=LO:HI")
        splits[name] = list(range(int(lo), int(hi)))
    return splits


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m jepa_agent.data.lerobot",
        description="LeRobot v3.0 dataset tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    conv = sub.add_parser("convert", help="convert a legacy dataset into the LeRobot v3.0 layout")
    conv.add_argument("kind", choices=("mp4", "frames", "ogbench-cube"), help="source layout kind")
    conv.add_argument("--src", type=Path, required=True, help="source dataset directory")
    conv.add_argument("--out", type=Path, required=True, help="output dataset root")
    conv.add_argument("--task", default="", help="task string written to meta/tasks.parquet")
    conv.add_argument("--robot-type", default="unknown")
    conv.add_argument("--source", default=None, help="sidecar 'source' provenance string")
    conv.add_argument("--license", default=None, help="sidecar license (SPDX identifier)")
    conv.add_argument("--overwrite", action="store_true", help="replace --out if it exists")
    conv.add_argument(
        "--stats-frame-stride",
        type=int,
        default=STATS_FRAME_STRIDE,
        help="image statistics over every Nth frame (default %(default)s)",
    )
    conv.add_argument(
        "--chunk-cap-mb",
        type=float,
        default=MP4_CHUNK_CAP / 2**20,
        help="size joined video files pack up to, in MiB (default %(default)s)",
    )
    mp4 = conv.add_argument_group("mp4 kind")
    mp4.add_argument("--subsets", nargs="*", default=None, help="subsets to convert (default: all)")
    mp4.add_argument(
        "--extra-files",
        nargs="*",
        default=EXTRA_FILES,
        help="subset files to copy (default: %(default)s); pass no names to disable",
    )
    frames = conv.add_argument_group("frames kind")
    frames.add_argument("--fps", type=int, default=DEFAULT_FPS, help="output frame rate")
    frames.add_argument(
        "--round-float",
        action="store_true",
        help="quantize float frames to the nearest uint8 level",
    )
    frames.add_argument("--keyframe-interval", type=int, default=KEYFRAME_INTERVAL)
    frames.add_argument("--preset", default="veryslow", help="x264rgb encoding preset")
    frames.add_argument(
        "--split-ratio",
        type=float,
        default=DEFAULT_SPLIT_RATIO,
        help="train fraction of the written split (default %(default)s)",
    )
    frames.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="seed of the written split (default %(default)s)",
    )
    conv.add_argument("--n-episodes", type=int)
    conv.add_argument("--workers", type=int, default=1)
    conv.add_argument("--val-fraction", type=float, default=0.1)
    conv.add_argument(
        "--split",
        action="append",
        metavar="NAME=LO:HI",
        help="ogbench-cube: a named split of source episodes [LO, HI) (repeatable; "
        "replaces --val-fraction)",
    )
    args = parser.parse_args(argv)

    if args.kind == "mp4":
        summary: dict[str, Any] = convert_mp4(
            args.src,
            args.out,
            subsets=args.subsets,
            extra_files=args.extra_files,
            task=args.task,
            robot_type=args.robot_type,
            source=args.source,
            license=args.license,
            chunk_cap_bytes=int(args.chunk_cap_mb * 2**20),
            stats_frame_stride=args.stats_frame_stride,
            overwrite=args.overwrite,
        )
    elif args.kind == "ogbench-cube":
        summary = convert_ogbench_cube(
            args.src,
            args.out,
            n_episodes=args.n_episodes,
            workers=args.workers,
            val_fraction=args.val_fraction,
            split_seed=args.split_seed,
            splits=_parse_splits(args.split) if args.split else None,
            fps=args.fps,
            preset=args.preset,
            chunk_cap_bytes=int(args.chunk_cap_mb * 2**20),
            stats_frame_stride=args.stats_frame_stride,
            source=args.source,
            license=args.license,
            overwrite=args.overwrite,
        )
    else:
        summary = convert_frames(
            args.src,
            args.out,
            fps=args.fps,
            round_float=args.round_float,
            keyframe_interval=args.keyframe_interval,
            preset=args.preset,
            task=args.task,
            robot_type=args.robot_type,
            source=args.source,
            license=args.license,
            stats_frame_stride=args.stats_frame_stride,
            split_ratio=args.split_ratio,
            split_seed=args.split_seed,
            overwrite=args.overwrite,
        )
    log.info("%s", json.dumps(summary))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

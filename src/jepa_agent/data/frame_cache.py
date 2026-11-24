"""A split's video frames decoded once and cached as raw uint8, read in place of the video.

Training a visual encoder from pixels decodes every sample's frames from the split's video:
random access decodes forward from the nearest keyframe, so data loading, not the GPU,
bounds the run. A frame cache decodes each episode once, in order, and stores the frames;
training then reads them with no decoding, and the model sees exactly the same pixels.

A cache sits beside the split it caches, at ``<split>/.frames/``, hidden so that
``ja data verify`` and ``ja data push`` leave it out of the collection:

- ``frames.npy``: every frame of every episode, the split's episodes in order,
  ``(frames, H, W, C)`` uint8;
- ``meta.json``: the format, the episode lengths and fingerprint it was built from
  (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.episode_fingerprint`), the frame
  shape and the video files it decoded.

Build one with ``scripts/build_cache.py frames <split>``; a dataset reads it with
``frame_cache=true`` (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.attach_frame_cache`).
:meth:`FrameCache.open` refuses a cache built from other episodes or other videos than the
split holds.

This module also holds what the feature cache (:mod:`jepa_agent.data.feature_cache`) shares
with it: :class:`NpyRows`, which reads rows of a ``.npy`` file with positional reads, and
:func:`building`, which builds a cache in a private temporary directory.
"""

import fcntl
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

FORMAT = "jepa-agent/frame-cache/v1"
FRAMES = "frames.npy"
META = "meta.json"


def frame_cache_dir(split: str | Path) -> Path:
    """Where one split's frame cache lives."""
    return Path(split) / ".frames"


@dataclass(frozen=True)
class BuildGuard:
    """Refuses to open a file of a cache that has been rebuilt since it was validated: the
    ``build_id`` its ``meta.json`` held then, compared with the one it holds now. A
    rebuild during a run would otherwise mix files of two builds."""

    meta_path: Path
    build_id: str | None

    def __call__(self) -> None:
        now = json.loads(self.meta_path.read_text()) if self.meta_path.is_file() else {}
        if now.get("build_id") != self.build_id:
            raise RuntimeError(f"{self.meta_path.parent} was rebuilt while in use; restart")


class NpyRows:
    """Rows of a ``.npy`` array read with positional reads (``os.pread``), not a memory
    map: a map in every data-loader worker charges the pages it touches to the job, and
    with many workers over hundreds of GB the kernel cannot reclaim them fast enough
    (cgroup OOM kills); read pages stay in the ordinary page cache, which it reclaims
    freely. Opened lazily, so a dataset pickles into its workers and each opens its own
    file descriptor."""

    def __init__(
        self,
        path: Path,
        row_shape: tuple[int, ...],
        dtype: np.dtype,
        guard: Callable[[], None] | None = None,
        rows: int | None = None,
    ) -> None:
        self.path, self.row_shape, self.dtype = path, tuple(row_shape), np.dtype(dtype)
        self.guard = guard  # checked once the file is open (:class:`BuildGuard`)
        self.rows = rows  # the row count the cache's record names
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        self._fd: int | None = None
        self._data_offset = 0

    def _header(self, f: Any) -> tuple[int, int]:
        """The row count in the ``.npy`` header of the open file ``f`` and where the rows
        start, refused unless dtype, row shape and count are the expected ones."""
        version = np.lib.format.read_magic(f)
        read_header = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, _, dtype = read_header(f)
        if dtype != self.dtype or tuple(shape[1:]) != self.row_shape:
            want = f"{self.dtype} (n, *{self.row_shape})"
            raise ValueError(f"{self.path}: {dtype} {shape}, expected {want}")
        if self.rows is not None and shape[0] != self.rows:
            raise ValueError(f"{self.path}: {shape[0]} rows, expected {self.rows}")
        return int(shape[0]), f.tell()

    def _open(self) -> int:
        if self._fd is None:
            with open(self.path, "rb") as f:
                _, self._data_offset = self._header(f)
                fd = os.dup(f.fileno())
            # checked after the open: a rebuild swapped in before it is caught as well as
            # one after, so the descriptor never reads a file of another build
            if self.guard is not None:
                try:
                    self.guard()
                except BaseException:
                    os.close(fd)
                    raise
            self._fd = fd
        return self._fd

    def verify(self) -> None:
        """Check that the file holds its header and every row, which a lazy open leaves to
        the first read."""
        with open(self.path, "rb") as f:
            rows, offset = self._header(f)
        size = os.path.getsize(self.path)
        if size < offset + rows * self.row_bytes:
            raise ValueError(f"{self.path} is truncated ({size} bytes for {rows} rows)")

    def read(self, rows: np.ndarray) -> np.ndarray:
        """The given rows, ``(len(rows), *row_shape)``."""
        fd = self._open()
        out = np.empty((len(rows), *self.row_shape), dtype=self.dtype)
        flat = out.reshape(len(rows), -1).view(np.uint8)
        for k, row in enumerate(rows):
            data = os.pread(fd, self.row_bytes, self._data_offset + int(row) * self.row_bytes)
            if len(data) != self.row_bytes:
                raise ValueError(f"{self.path}: short read at row {row}")
            flat[k] = np.frombuffer(data, dtype=np.uint8)
        return out

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_fd": None}


def episode_rows(offsets: np.ndarray, episode: int, frames: list[int]) -> np.ndarray:
    """The rows of ``frames`` of ``episode`` in an array of every episode's rows in order
    (``offsets``: each episode's first row, then the total), refused unless each frame lies
    inside the episode (one past it would read the next episode's row)."""
    length = int(offsets[episode + 1] - offsets[episode])
    positions = np.asarray(frames, dtype=np.int64)
    if positions.size and (positions.min() < 0 or positions.max() >= length):
        raise IndexError(f"frames {frames} outside an episode of {length} cached rows")
    return offsets[episode] + positions


@contextmanager
def building(out: Path, *, overwrite: bool) -> Iterator[Path]:
    """A private temporary directory beside ``out`` to build a cache in, renamed to ``out``
    when the block completes and removed if it fails. An exclusive lock on a file beside
    ``out`` keeps a second build of the same cache out; the system releases it when its
    process ends, even when killed, so a preempted build never blocks a rerun. An overwrite
    swaps the old cache out only once the new one is complete, and puts it back if the swap
    fails."""
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = os.open(out.with_name(f".{out.name}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise FileExistsError(f"another build of {out} is running") from None
        _recover(out)
        if out.exists() and not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite to rebuild it")
        tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
        try:
            yield tmp
            _swap_in(tmp, out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # gone after the swap; left on failure
    finally:
        os.close(lock)  # releases the lock


def _recover(out: Path) -> None:
    """Clean up after builds of ``out`` killed partway, under the build lock: put back
    the old cache of a swap killed between moving it out and moving the new one in, and
    remove what killed builds and swaps left (their temporary and old directories)."""
    olds = sorted(out.parent.glob(f".{out.name}.old-*"), key=lambda p: p.stat().st_mtime)
    if not out.exists():
        for parent in reversed(olds):  # the newest old cache is the last one in place
            if (parent / out.name).is_dir():
                (parent / out.name).rename(out)
                break
    for leftover in [*olds, *out.parent.glob(f".{out.name}.tmp-*")]:
        shutil.rmtree(leftover, ignore_errors=True)


def _swap_in(new: Path, out: Path) -> None:
    """Rename ``new`` to ``out``, replacing an existing ``out`` only once ``new`` is in
    place, and restoring it if the rename fails."""
    if not out.exists():
        new.rename(out)
        return
    old = Path(tempfile.mkdtemp(prefix=f".{out.name}.old-", dir=out.parent)) / out.name
    out.rename(old)
    try:
        new.rename(out)
    except BaseException:
        old.rename(out)
        raise
    finally:
        if out.exists():
            shutil.rmtree(old.parent, ignore_errors=True)


@dataclass
class FrameCache:
    """One split's cached frames."""

    root: Path
    meta: dict[str, Any]
    offsets: np.ndarray  # first row of every episode, then the total
    _frames: NpyRows = field(repr=False)

    @classmethod
    def open(cls, split: str | Path, episode_lengths: list[int], fingerprint: str) -> "FrameCache":
        root = frame_cache_dir(split)
        meta_path = root / META
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"no frame cache at {root}; build it with scripts/build_cache.py frames"
            )
        meta = json.loads(meta_path.read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{root}: format {meta.get('format')!r}, expected {FORMAT!r}")
        if (
            list(meta["episode_lengths"]) != [int(n) for n in episode_lengths]
            or meta.get("episodes_sha256") != fingerprint
        ):
            raise ValueError(f"{root} was built from other episodes than {split} holds")
        offsets = np.concatenate([[0], np.cumsum(meta["episode_lengths"])]).astype(np.int64)
        guard = BuildGuard(meta_path, meta.get("build_id"))
        frames = NpyRows(
            root / FRAMES, tuple(meta["shape"]), np.dtype(np.uint8), guard, int(offsets[-1])
        )
        return cls(root=root, meta=meta, offsets=offsets, _frames=frames)

    def verify(self) -> None:
        """Check that the frames file holds every row (:meth:`NpyRows.verify`)."""
        self._frames.verify()

    def rows(self, episode: int, indices: list[int]) -> torch.Tensor:
        """Frames ``indices`` of ``episode``, uint8 ``(len(indices), H, W, C)``."""
        return torch.from_numpy(self._frames.read(episode_rows(self.offsets, episode, indices)))


class _Decodable(Protocol):
    root: Path

    @property
    def episode_lengths(self) -> list[int]: ...

    def decode(self, episode: int, indices: list[int]) -> torch.Tensor: ...

    def video_files(self) -> list[str]: ...

    def episode_fingerprint(self) -> str: ...


def write_frame_cache(reader: _Decodable, *, chunk: int = 256, overwrite: bool = False) -> Path:
    """Decode every episode of ``reader``'s split once, in order, into its frame cache
    (built in a private temporary directory, see :func:`building`): always from the video,
    even when the reader has a frame cache attached. Returns the cache directory."""
    root = frame_cache_dir(reader.root)
    lengths = [int(n) for n in reader.episode_lengths]
    with building(root, overwrite=overwrite) as tmp:
        out: np.memmap | None = None
        offset = 0
        for episode, n in enumerate(lengths):
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                frames = reader.decode(episode, list(range(start, stop))).numpy()
                if out is None:  # the frame shape, from the first decoded frames
                    shape = (sum(lengths), *frames.shape[1:])
                    out = np.lib.format.open_memmap(
                        tmp / FRAMES, mode="w+", dtype=np.uint8, shape=shape
                    )
                if frames.shape != (stop - start, *out.shape[1:]):
                    raise ValueError(
                        f"{reader.root} episode {episode} frames {start}:{stop} decoded to "
                        f"{frames.shape}, expected {(stop - start, *out.shape[1:])}"
                    )
                out[offset + start : offset + stop] = frames
            offset += n
        if out is None:
            raise ValueError(f"{reader.root} has no frames to cache")
        frame_shape = [int(v) for v in out.shape[1:]]
        out.flush()
        del out
        meta = {
            "format": FORMAT,
            "episode_lengths": lengths,
            "episodes_sha256": reader.episode_fingerprint(),
            "build_id": uuid.uuid4().hex,
            "shape": frame_shape,
            "dtype": "uint8",
            "videos": reader.video_files(),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (tmp / META).write_text(json.dumps(meta, indent=1))
    return root

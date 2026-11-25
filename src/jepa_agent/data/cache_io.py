"""What the frame cache and the feature cache share: reading rows of ``.npy`` files with
positional reads, writing them a chunk at a time, and building a cache beside its split
the way a collection is written (:func:`building`).

Reads go through :class:`NpyRows`, not memory maps. The kernel charges page cache to the
job's memory cgroup either way, but it reclaims clean pages that no process maps more
readily than mapped ones, which every data-loader worker would otherwise hold over
hundreds of GB (cgroup OOM kills). Writes go through :class:`NpyWriter`, plain writes the
kernel paces to the disk and writes back as they go, where a writable map's dirty pages
pile up, charged to the job, until written back.
"""

import glob
import json
import logging
import os
import shutil
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from jepa_agent.data.lerobot import recover_replaced, replace_dir
from jepa_agent.hub import lock_beside

log = logging.getLogger(__name__)

#: Row files a process keeps open at once; reading one more closes the least recently
#: read. A worker of a run over many feature shards would otherwise hold one descriptor
#: per shard and run out ("Too many open files"). ``JEPA_CACHE_OPEN_FILES`` overrides it.
MAX_OPEN_FILES = int(os.environ.get("JEPA_CACHE_OPEN_FILES", "64"))
if MAX_OPEN_FILES < 1:
    raise ValueError(f"JEPA_CACHE_OPEN_FILES must be at least 1, got {MAX_OPEN_FILES}")
_OPEN: "OrderedDict[int, weakref.ref[NpyRows]]" = OrderedDict()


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
    """Rows of a ``.npy`` array read with positional reads (``os.preadv``), one read per
    run of consecutive rows. Opened lazily and closed again when :data:`MAX_OPEN_FILES`
    others are read more recently, so a dataset pickles into its workers with no open
    descriptor and a worker holds a bounded number."""

    def __init__(
        self,
        path: Path,
        row_shape: tuple[int, ...],
        dtype: DTypeLike,
        guard: Callable[[], None] | None = None,
        rows: int | None = None,
    ) -> None:
        self.path, self.row_shape, self.dtype = path, tuple(row_shape), np.dtype(dtype)
        self.guard = guard  # checked each time the file is opened (:class:`BuildGuard`)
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
        _OPEN[id(self)] = weakref.ref(self)
        _OPEN.move_to_end(id(self))
        while len(_OPEN) > MAX_OPEN_FILES:
            _, ref = _OPEN.popitem(last=False)
            if (least_recent := ref()) is not None:
                least_recent.close()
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
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((len(rows), *self.row_shape), dtype=self.dtype)
        if not len(rows):
            return out
        fd = self._open()
        flat = out.reshape(len(rows), -1).view(np.uint8)  # (rows, row_bytes)
        breaks = np.flatnonzero(np.diff(rows) != 1) + 1  # where a run of consecutive rows ends
        for start, stop in zip([0, *breaks], [*breaks, len(rows)], strict=True):
            buffer = memoryview(flat[start:stop].reshape(-1))
            offset = self._data_offset + int(rows[start]) * self.row_bytes
            done = 0
            while done < len(buffer):  # a read may return fewer bytes than asked
                got = os.preadv(fd, [buffer[done:]], offset + done)
                if got == 0:
                    raise ValueError(f"{self.path}: short read at row {rows[start]}")
                done += got
        return out

    def close(self) -> None:
        _OPEN.pop(id(self), None)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_fd": None}


class NpyWriter:
    """A ``.npy`` file of ``rows`` rows written in order, a chunk at a time, with plain
    writes: its header first, then each chunk as it comes. Refuses a chunk of another
    shape or dtype, and more rows than the header names; :meth:`close` refuses fewer. A
    context manager, which closes the file however the block ends."""

    def __init__(self, path: Path, rows: int, row_shape: tuple[int, ...], dtype: DTypeLike) -> None:
        self.path, self.rows = path, int(rows)
        self.row_shape, self.dtype = tuple(int(v) for v in row_shape), np.dtype(dtype)
        self.written = 0
        self._file = open(path, "wb")  # noqa: SIM115 -- closed by close() or __exit__
        header = {
            "descr": np.lib.format.dtype_to_descr(self.dtype),
            "fortran_order": False,
            "shape": (self.rows, *self.row_shape),
        }
        np.lib.format.write_array_header_2_0(self._file, header)

    def write(self, chunk: np.ndarray) -> None:
        if chunk.dtype != self.dtype or tuple(chunk.shape[1:]) != self.row_shape:
            raise ValueError(
                f"{self.path}: a chunk of {chunk.dtype} {chunk.shape}, expected "
                f"{self.dtype} (n, *{self.row_shape})"
            )
        if self.written + len(chunk) > self.rows:
            raise ValueError(f"{self.path}: more than the {self.rows} rows its header names")
        self._file.write(np.ascontiguousarray(chunk).data)
        self.written += len(chunk)

    def close(self) -> None:
        self._file.close()
        if self.written != self.rows:
            raise ValueError(f"{self.path}: {self.written} rows written of {self.rows}")

    def __enter__(self) -> "NpyWriter":
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self._file.close()


def read_meta(meta_path: Path, form: str, fields: tuple[str, ...]) -> dict[str, Any]:
    """A cache's ``meta.json``, refused (``ValueError``, which a rebuild treats as stale)
    unless it is a JSON object of format ``form`` holding every one of ``fields``."""
    meta = json.loads(meta_path.read_text())  # a JSONDecodeError is a ValueError
    root = meta_path.parent
    if not isinstance(meta, dict):
        raise ValueError(f"{root}: {meta_path.name} is not a JSON object")
    if meta.get("format") != form:
        raise ValueError(f"{root}: format {meta.get('format')!r}, expected {form!r}")
    missing = [f for f in fields if f not in meta]
    if missing:
        raise ValueError(f"{root}: {meta_path.name} lacks {missing}; rebuild the cache")
    return meta


def episode_rows(offsets: np.ndarray, episode: int, frames: list[int]) -> np.ndarray:
    """The rows of ``frames`` of ``episode`` in an array of every episode's rows in order
    (``offsets``: each episode's first row, then the total), refused unless each frame lies
    inside the episode (one past it would read the next episode's row). ``episode`` counts
    from 0: a negative one, which numpy would read from the end, is refused too."""
    if not 0 <= episode < len(offsets) - 1:
        raise IndexError(f"episode {episode} outside a cache of {len(offsets) - 1} episodes")
    length = int(offsets[episode + 1] - offsets[episode])
    positions = np.asarray(frames, dtype=np.int64)
    if positions.size and (positions.min() < 0 or positions.max() >= length):
        raise IndexError(f"frames {frames} outside an episode of {length} cached rows")
    return offsets[episode] + positions


@contextmanager
def building(
    out: Path,
    *,
    overwrite: bool,
    skip_if: Callable[[], bool] | None = None,
    collection: Path | None = None,
) -> Iterator[Path | None]:
    """A new directory beside ``out`` to build a cache in, swapped in for ``out`` when the
    block completes (:func:`~jepa_agent.data.lerobot.replace_dir`) and removed if it
    fails, under the lock a collection writer takes
    (:func:`~jepa_agent.hub.lock_beside`): a second build of the same cache is
    refused, the system releases the lock when its process ends, so a killed build never
    blocks a rerun, and an overwrite puts the old cache back if the swap fails. Holding the
    lock, it first puts right what killed builds left (the cache a killed swap moved aside,
    their unfinished directories).

    ``collection`` is the collection whose split the cache sits in. The build holds its
    lock too, shared with other cache builds, so a writer replacing the collection
    (:class:`~jepa_agent.data.collection.CollectionWriter`) and a build never run at once:
    a cache is never stamped for data replaced while it was built, nor swapped into a
    collection moved aside.

    With ``skip_if``, a build waits for the locks instead of refusing them, then yields None,
    building nothing, when ``skip_if()`` finds the cache (as the lock leaves it) valid.
    The directory is made under the umask, as ``out`` would be, so a cache one user builds
    others can read and, as the umask allows, rebuild."""
    wait = skip_if is not None
    locks = [] if collection is None else [lock_beside(collection, wait=wait, shared=True)]
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        locks.append(lock_beside(out, wait=wait))
        recover_replaced(out)
        for leftover in out.parent.glob(f".{glob.escape(out.name)}.tmp-*"):
            shutil.rmtree(leftover, ignore_errors=True)  # a killed build's directory
        if skip_if is not None and skip_if():
            yield None
            return
        if out.exists() and not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite to rebuild it")
        tmp = out.with_name(f".{out.name}.tmp-{uuid.uuid4().hex}")
        tmp.mkdir()  # 0o777 under the umask, unlike tempfile.mkdtemp's 0o700
        try:
            yield tmp
            replace_dir(tmp, out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # gone after the swap; left on failure
    finally:
        for lock in reversed(locks):
            os.close(lock)  # releases the lock

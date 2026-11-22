"""A split's video frames decoded once and cached as raw uint8, read in place of the video.

Training a visual encoder from pixels decodes every sample's frames from the split's video:
random access decodes forward from the nearest keyframe, so data loading, not the GPU,
bounds the run. A frame cache decodes each episode once, in order, and stores the frames;
training then reads them with no decoding, and the model sees exactly the same pixels.

A cache sits beside the split it caches, at ``<split>/frames/``:

- ``frames.npy``: every frame of every episode, the split's episodes in order,
  ``(frames, H, W, C)`` uint8. Frames are read with positional reads (``os.pread``), not a
  memory map: a map in every data-loader worker charges the pages it touches to the job,
  and with many workers over hundreds of GB of frames the kernel cannot reclaim them fast
  enough (cgroup OOM kills); read pages stay in the ordinary page cache, which it reclaims
  freely;
- ``meta.json``: the format, the episode lengths it was built from, the frame shape and the
  video files it decoded.

Build one with ``scripts/build_cache.py frames <split>``; a dataset reads it with
``frame_cache=true`` (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.attach_frame_cache`).
:meth:`FrameCache.open` refuses a cache built from other episodes than the split holds
(:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.episode_fingerprint`).
"""

import json
import os
import shutil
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
    return Path(split) / "frames"


@dataclass
class FrameCache:
    """One split's cached frames, opened lazily so a dataset can be pickled into its
    workers (each worker opens its own file descriptor)."""

    root: Path
    meta: dict[str, Any]
    offsets: np.ndarray
    _fd: int | None = field(default=None, repr=False)
    _data_offset: int = field(default=0, repr=False)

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
        return cls(root=root, meta=meta, offsets=offsets)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self) -> None:
        self.close()

    def _open(self) -> int:
        if self._fd is None:
            path = self.root / FRAMES
            with open(path, "rb") as f:  # the .npy header: where the frames start
                version = np.lib.format.read_magic(f)
                read_header = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = read_header(f)
                if dtype != np.uint8 or tuple(shape[1:]) != tuple(self.meta["shape"]):
                    raise ValueError(
                        f"{path}: {dtype} {shape}, expected uint8 (n, *{self.meta['shape']})"
                    )
                self._data_offset = f.tell()
            self._fd = os.open(path, os.O_RDONLY)
        return self._fd

    def rows(self, episode: int, indices: list[int]) -> torch.Tensor:
        """Frames ``indices`` of ``episode``, uint8 ``(len(indices), H, W, C)``."""
        length = int(self.offsets[episode + 1] - self.offsets[episode])
        if any(not 0 <= int(i) < length for i in indices):
            raise IndexError(f"frames {indices} outside an episode of {length} cached frames")
        fd = self._open()
        h, w, c = (int(v) for v in self.meta["shape"])
        size = h * w * c
        out = np.empty((len(indices), h, w, c), dtype=np.uint8)
        flat = out.reshape(len(indices), size)
        for k, i in enumerate(indices):
            row = int(self.offsets[episode]) + int(i)
            data = os.pread(fd, size, self._data_offset + row * size)
            if len(data) != size:
                raise ValueError(f"{self.root / FRAMES}: short read at frame {row}")
            flat[k] = np.frombuffer(data, dtype=np.uint8)
        return torch.from_numpy(out)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_fd": None}


class _Decodable(Protocol):
    root: Path

    @property
    def episode_lengths(self) -> list[int]: ...

    def frames(self, episode: int, indices: list[int]) -> torch.Tensor: ...

    def video_files(self) -> list[str]: ...

    def episode_fingerprint(self) -> str: ...


def write_frame_cache(reader: _Decodable, *, chunk: int = 256, overwrite: bool = False) -> Path:
    """Decode every episode of ``reader``'s split once, in order, into its frame cache.

    Written to a temporary directory and moved into place when complete, so an interrupted
    build leaves no cache. Returns the cache directory."""
    root = frame_cache_dir(reader.root)
    if (root / META).is_file() and not overwrite:
        raise FileExistsError(f"{root} exists; pass overwrite=True to rebuild it")
    lengths = [int(n) for n in reader.episode_lengths]
    tmp = root.with_name("frames.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out: np.memmap | None = None
    offset = 0
    for episode, n in enumerate(lengths):
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            frames = reader.frames(episode, list(range(start, stop))).numpy()
            if out is None:  # the frame shape, from the first decoded frames
                out = np.lib.format.open_memmap(
                    tmp / FRAMES, mode="w+", dtype=np.uint8, shape=(sum(lengths), *frames.shape[1:])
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
    shape = [int(v) for v in out.shape[1:]]
    out.flush()
    del out
    meta = {
        "format": FORMAT,
        "episode_lengths": lengths,
        "episodes_sha256": reader.episode_fingerprint(),
        "shape": shape,
        "dtype": "uint8",
        "videos": reader.video_files(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (tmp / META).write_text(json.dumps(meta, indent=1))
    shutil.rmtree(root, ignore_errors=True)
    tmp.rename(root)
    return root

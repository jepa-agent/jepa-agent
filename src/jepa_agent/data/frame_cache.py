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
  (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.episode_fingerprint`), the row count
  and the shape of one row, the video files it decoded and the torchcodec and FFmpeg
  versions that decoded them.

Build one with ``python -m jepa_agent.data.build_cache frames <split>``; a dataset reads it with
``frame_cache=true`` (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.attach_frame_cache`).
:meth:`FrameCache.open` refuses a cache built from other episodes or other videos than the
split holds.

The rows are read with positional reads and written a chunk at a time
(:mod:`jepa_agent.data.cache_io`), and the cache is built the way a collection is written
(:func:`~jepa_agent.data.cache_io.building`).
"""

import json
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from jepa_agent.data.cache_io import (
    BuildGuard,
    NpyRows,
    NpyWriter,
    building,
    episode_rows,
    read_meta,
)
from jepa_agent.data.video_io import decoder_versions

FORMAT = "jepa-agent/frame-cache/v1"
FRAMES = "frames.npy"
META = "meta.json"


def frame_cache_dir(split: str | Path) -> Path:
    """Where one split's frame cache lives."""
    return Path(split) / ".frames"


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
                f"no frame cache at {root}; build it with "
                "python -m jepa_agent.data.build_cache frames"
            )
        meta = read_meta(meta_path, FORMAT, ("episode_lengths", "shape"))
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


def write_frame_cache(
    reader: _Decodable,
    *,
    chunk: int = 256,
    overwrite: bool = False,
    skip_if: Callable[[], bool] | None = None,
) -> Path | None:
    """Decode every episode of ``reader``'s split once, in order, into its frame cache:
    always from the video, even when the reader has a frame cache attached. The frames are
    written ``chunk`` at a time as they are decoded, and the cache is built beside its
    final place and swapped in (:func:`~jepa_agent.data.cache_io.building`, which also
    takes ``overwrite`` and ``skip_if``). Returns the cache directory, or None when
    ``skip_if`` found the cache valid and nothing was built."""
    root = frame_cache_dir(reader.root)
    lengths = [int(n) for n in reader.episode_lengths]
    if not sum(lengths):
        raise ValueError(f"{reader.root} has no frames to cache")
    with (
        building(root, overwrite=overwrite, skip_if=skip_if, collection=reader.root.parent) as tmp,
        ExitStack() as files,
    ):
        if tmp is None:
            return None
        out: NpyWriter | None = None
        for episode, n in enumerate(lengths):
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                frames = reader.decode(episode, list(range(start, stop))).numpy()
                if out is None:  # the frame shape, from the first decoded frames
                    out = files.enter_context(
                        NpyWriter(tmp / FRAMES, sum(lengths), frames.shape[1:], np.uint8)
                    )
                if frames.shape != (stop - start, *out.row_shape):
                    raise ValueError(
                        f"{reader.root} episode {episode} frames {start}:{stop} decoded to "
                        f"{frames.shape}, expected {(stop - start, *out.row_shape)}"
                    )
                out.write(frames)
        assert out is not None
        out.close()
        meta = {
            "format": FORMAT,
            "episode_lengths": lengths,
            "episodes_sha256": reader.episode_fingerprint(),
            "build_id": uuid.uuid4().hex,
            "rows": out.rows,
            "shape": list(out.row_shape),
            "dtype": "uint8",
            "videos": reader.video_files(),
            "decoder": decoder_versions(),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (tmp / META).write_text(json.dumps(meta, indent=1))
    return root

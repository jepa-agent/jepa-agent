"""Video decoding, isolated behind one module.

torchcodec decodes through FFmpeg, replacing the unmaintained decord. Readers
use :func:`get_video_decoder` rather than torchcodec directly so the backend
can be swapped in one place.
"""

import ctypes
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

#: Decoders kept resident per process, most recently used last. Keyed by pid:
#: a forked dataloader worker inherits the parent's entries, but their FFmpeg
#: state is dead there — a fresh key misses and the stale entries are dropped.
_DECODERS: OrderedDict[tuple[int, str], Any] = OrderedDict()
#: Room for every video a run reads (one per split and camera view), so no decoder is
#: reopened after its first use: a run that reads more files than this reopens one on
#: most samples. Evicted decoders' memory goes back to the OS (``_malloc_trim``). A
#: resident decoder costs about 4 MB. ``JEPA_VIDEO_DECODER_CACHE`` overrides the size.
_DECODER_CACHE_SIZE = int(os.environ.get("JEPA_VIDEO_DECODER_CACHE", "32"))
if _DECODER_CACHE_SIZE < 1:
    raise ValueError(f"JEPA_VIDEO_DECODER_CACHE must be at least 1, got {_DECODER_CACHE_SIZE}")

#: glibc's ``malloc_trim``, looked up on first use; False where there is none
_malloc_trim: Any = None
#: evictions between trims; memory stays as flat as trimming on every one, at a
#: quarter of the cost
_TRIM_EVERY = 32
_evictions = 0


def release_freed_memory() -> None:
    """Return the allocator's freed pages to the OS (glibc ``malloc_trim``).

    Closing a decoder frees its FFmpeg buffers, but glibc keeps the pages, so a
    dataloader worker that keeps reopening decoders grows without bound (PushT,
    11 video files through 8 cache slots: about 1.3 GB per worker per hour; one
    decoder per sample: about 1 MB per sample). ``malloc_trim(0)`` hands them
    back. A no-op where the C library has no ``malloc_trim`` (macOS, musl,
    Windows).
    """
    global _malloc_trim
    if _malloc_trim is None:
        try:  # the symbols already loaded into this process, libc among them
            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            _malloc_trim = trim
        except (OSError, TypeError, AttributeError):
            _malloc_trim = False
    if _malloc_trim:
        _malloc_trim(0)


def video_decoder_cls() -> Any:
    """The torchcodec ``VideoDecoder`` class, imported lazily.

    torchcodec loads FFmpeg's shared libraries at import time, so on a machine
    without them the import itself fails with a bare loader error. This turns
    that failure into a RuntimeError naming the requirement and how to meet it.
    """
    try:
        from torchcodec.decoders import VideoDecoder
    except Exception as e:
        raise RuntimeError(
            "torchcodec requires FFmpeg shared libraries (versions 4-7), which could "
            "not be loaded. Install them with your system package manager, "
            "`conda install ffmpeg`, or use the project container."
        ) from e
    return VideoDecoder


def decoder_versions() -> dict[str, str | None]:
    """The torchcodec and FFmpeg versions that decode in this process, for a record of
    what produced decoded frames (another FFmpeg may decode a few pixels differently).
    FFmpeg's is None where torchcodec's private call that reports it has moved."""
    video_decoder_cls()  # FFmpeg loaded, or the RuntimeError that says how to get it
    import torchcodec

    try:
        from torchcodec._core import get_ffmpeg_library_versions

        ffmpeg = get_ffmpeg_library_versions().get("ffmpeg_version")
    except (ImportError, AttributeError):
        ffmpeg = None
    return {
        "torchcodec": str(torchcodec.__version__),
        "ffmpeg": None if ffmpeg is None else str(ffmpeg),
    }


def forget_videos(root: str | Path) -> None:
    """Drop this process's cached decoders of the videos under ``root``, whose files
    are being replaced: a cached decoder would keep serving the old frames."""
    root = Path(root).resolve()
    for key in [k for k in _DECODERS if Path(k[1]).resolve().is_relative_to(root)]:
        del _DECODERS[key]


def get_video_decoder(path: str | Path) -> Any:
    """A cached torchcodec decoder for one video file, per process.

    Opening a decoder costs a full FFmpeg open; the LeRobot v3.0 reader decodes
    windows out of files that serve many episodes, so the decoder is kept
    resident (bounded, LRU) instead of re-opened per window.
    """
    global _evictions
    VideoDecoder = video_decoder_cls()

    # seek_mode="approximate": exact mode's per-open full-file index scan leaks
    # native memory (~11KB/open), which OOM-kills long dataloader runs. Our
    # episode files are constant-fps, where approximate seeking is
    # frame-accurate — verified bitwise against exact mode.
    pid = os.getpid()
    key = (pid, str(path))
    decoder = _DECODERS.get(key)
    if decoder is None:
        for stale in [k for k in _DECODERS if k[0] != pid]:
            del _DECODERS[stale]
        decoder = VideoDecoder(
            str(path),
            dimension_order="NHWC",
            seek_mode="approximate",
            num_ffmpeg_threads=1,
        )
        _DECODERS[key] = decoder
        while len(_DECODERS) > _DECODER_CACHE_SIZE:
            _DECODERS.popitem(last=False)  # frees the decoder's buffers
            _evictions += 1
            if _evictions % _TRIM_EVERY == 0:
                release_freed_memory()
    else:
        _DECODERS.move_to_end(key)
    return decoder

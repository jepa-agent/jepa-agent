"""Video decoding, isolated behind one module.

torchcodec decodes through FFmpeg, replacing the unmaintained decord. Readers
use :func:`get_video_decoder` rather than torchcodec directly so the backend
can be swapped in one place.
"""

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

#: Decoders kept resident per process, most recently used last. Keyed by pid:
#: a forked dataloader worker inherits the parent's entries, but their FFmpeg
#: state is dead there — a fresh key misses and the stale entries are dropped.
_DECODERS: OrderedDict[tuple[int, str], Any] = OrderedDict()
#: Room for every video a run reads (one per split and camera view): a run that reads
#: more files than this reopens decoders on most samples, and each reopen leaks native
#: memory (about 0.2 MB per sample with 22 files and 8 slots, enough to exhaust 100 GB
#: within an hour of training). A resident decoder costs about 4 MB.
#: ``JEPA_VIDEO_DECODER_CACHE`` overrides the size.
_DECODER_CACHE_SIZE = int(os.environ.get("JEPA_VIDEO_DECODER_CACHE", "32"))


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


def get_video_decoder(path: str | Path) -> Any:
    """A cached torchcodec decoder for one video file, per process.

    Opening a decoder costs a full FFmpeg open; the LeRobot v3.0 reader decodes
    windows out of files that serve many episodes, so the decoder is kept
    resident (bounded, LRU) instead of re-opened per window.
    """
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
            _DECODERS.popitem(last=False)
    else:
        _DECODERS.move_to_end(key)
    return decoder

"""Video decoding for episode files, isolated behind one function.

torchcodec decodes through FFmpeg, replacing the unmaintained decord. Datasets
import :func:`read_frames` (or :func:`get_video_decoder`) rather than torchcodec
directly so the backend can be swapped in one place.
"""

import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

#: Decoders kept resident per process, most recently used last. Keyed by pid:
#: a forked dataloader worker inherits the parent's entries, but their FFmpeg
#: state is dead there — a fresh key misses and the stale entries are dropped.
_DECODERS: OrderedDict[tuple[int, str], Any] = OrderedDict()
_DECODER_CACHE_SIZE = 8


def get_video_decoder(path: str | Path) -> Any:
    """A cached torchcodec decoder for one video file, per process.

    Opening a decoder costs a full FFmpeg open; the LeRobot v3.0 reader decodes
    windows out of files that serve many episodes, so the decoder is kept
    resident (bounded, LRU) instead of re-opened per window.
    """
    from torchcodec.decoders import VideoDecoder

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


def read_frames(path: str | Path, indices: Sequence[int]) -> torch.Tensor:
    """Decode the given frame indices from a video file.

    Returns a uint8 tensor of shape (len(indices), H, W, C).
    """
    decoder = get_video_decoder(path)
    return decoder.get_frames_at(indices=[int(i) for i in indices]).data

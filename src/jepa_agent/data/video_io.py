"""Video decoding for episode files, isolated behind one function.

torchcodec decodes through FFmpeg with exact seeking, replacing the unmaintained
decord. Datasets import :func:`read_frames` rather than torchcodec directly so
the backend can be swapped in one place.
"""

from collections.abc import Sequence
from pathlib import Path

import torch


def read_frames(path: str | Path, indices: Sequence[int]) -> torch.Tensor:
    """Decode the given frame indices from a video file.

    Returns a uint8 tensor of shape (len(indices), H, W, C).
    """
    from torchcodec.decoders import VideoDecoder

    # seek_mode="approximate": exact mode's per-open full-file index scan leaks
    # native memory (~11KB/open), which OOM-kills long dataloader runs. Our
    # episode files are constant-fps, where approximate seeking is
    # frame-accurate — verified bitwise against exact mode.
    decoder = VideoDecoder(
        str(path),
        dimension_order="NHWC",
        seek_mode="approximate",
        num_ffmpeg_threads=1,
    )
    return decoder.get_frames_at(indices=list(indices)).data

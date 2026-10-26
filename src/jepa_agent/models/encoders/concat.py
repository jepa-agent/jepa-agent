"""Several inputs on one channel axis, each through an encoder, tokens concatenated."""

from collections.abc import Sequence

import torch
from torch import nn

from jepa_agent.models.base import Encoder


class ConcatEncoder(Encoder):
    """Inputs stacked on the channel axis (``channels`` per part, in order), each part
    through its encoder, the tokens concatenated part after part.

    The parts can be camera views of one scene (an RGB side and an RGB wrist view: one
    ``encoder`` shared by every part, one backbone in memory) or different image inputs
    (an RGB view and a depth map: ``encoders``, one per part). The parts must agree on
    ``emb_dim``; ``num_tokens`` is the sum of theirs, and ``token_slices[k]`` locates
    part ``k``'s tokens in the output.
    """

    def __init__(
        self,
        channels: Sequence[int],
        encoder: Encoder | None = None,
        encoders: Sequence[Encoder] | None = None,
    ) -> None:
        super().__init__()
        if (encoder is None) == (encoders is None):
            raise ValueError("pass one shared encoder or encoders, one per part")
        self.channels = [int(c) for c in channels]
        if not self.channels or min(self.channels) < 1:
            raise ValueError(f"channels must be positive counts, got {self.channels}")
        parts = [encoder] * len(self.channels) if encoder is not None else list(encoders or [])
        if len(parts) != len(self.channels):
            raise ValueError(f"{len(parts)} encoders for {len(self.channels)} parts")
        widths = {p.emb_dim for p in parts}
        if len(widths) != 1:
            raise ValueError(f"the parts' encoders differ in emb_dim: {sorted(widths)}")
        # a shared encoder is registered once; part k runs encoders[index[k]]
        self.encoders = nn.ModuleList([encoder] if encoder is not None else parts)
        self.index = [0] * len(parts) if encoder is not None else list(range(len(parts)))
        self.emb_dim = widths.pop()
        counts = [p.num_tokens for p in parts]
        starts = [sum(counts[:k]) for k in range(len(counts))]
        self.token_slices = [slice(s, s + n) for s, n in zip(starts, counts, strict=True)]
        self.num_tokens = sum(counts)
        modalities = {p.modalities for p in parts}
        if len(modalities) != 1:
            raise ValueError(f"the parts' encoders emit different modalities: {modalities}")
        self.modalities = modalities.pop()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(b, t, sum(channels), H, W)`` -> ``(b, t, num_tokens, emb_dim)``."""
        if x.shape[2] != sum(self.channels):
            raise ValueError(f"expected {sum(self.channels)} channels, got {x.shape[2]}")
        parts = x.split(self.channels, dim=2)
        return torch.cat(
            [self.encoders[i](p) for i, p in zip(self.index, parts, strict=True)], dim=2
        )

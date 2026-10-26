"""Several inputs on one channel axis, each through an encoder, the outputs concatenated."""

from collections.abc import Sequence

import torch
from torch import nn

from jepa_agent.models.base import Encoder, Fusion


class ConcatEncoder(Encoder):
    """Inputs stacked on the channel axis (``channels`` per part, in order), each part
    through its encoder, the parts' tokens concatenated per :class:`~jepa_agent.models.base.Fusion`.

    The parts can be camera views of one scene (an RGB side and an RGB wrist view: one
    ``encoder`` shared by every part, one backbone in memory) or different image inputs
    (an RGB view and a depth map: ``encoders``, one per part).

    - ``TOKEN`` concatenates on the token axis: ``num_tokens`` is the sum of the parts',
      which must agree on ``emb_dim``.
    - ``BROADCAST`` concatenates on the embedding axis: ``emb_dim`` is the sum of the
      parts', which must agree on ``num_tokens``, except that a one-token part is copied
      onto every token (as :class:`~jepa_agent.models.encoders.VisualProprioEncoder` does
      with proprio).

    ``part_slices[k]`` locates part ``k`` on the concatenated axis.
    """

    def __init__(
        self,
        channels: Sequence[int],
        encoder: Encoder | None = None,
        encoders: Sequence[Encoder] | None = None,
        fusion: Fusion | str = Fusion.TOKEN,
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
        modalities = {p.modalities for p in parts}
        if len(modalities) != 1:
            raise ValueError(f"the parts' encoders emit different modalities: {modalities}")
        self.modalities = modalities.pop()
        self.fusion = Fusion(fusion)
        widths, counts = [p.emb_dim for p in parts], [p.num_tokens for p in parts]
        if self.fusion is Fusion.TOKEN:
            if len(set(widths)) != 1:
                raise ValueError(f"token fusion needs one emb_dim, got {sorted(set(widths))}")
            self.emb_dim, self.num_tokens, sizes = widths[0], sum(counts), counts
        else:
            grids = set(counts) - {1}
            if len(grids) > 1:
                raise ValueError(f"broadcast fusion needs one token count, got {sorted(grids)}")
            self.emb_dim, self.num_tokens, sizes = sum(widths), grids.pop() if grids else 1, widths
        starts = [sum(sizes[:k]) for k in range(len(sizes))]
        self.part_slices = [slice(s, s + n) for s, n in zip(starts, sizes, strict=True)]
        # a shared encoder is registered once; part k runs encoders[index[k]]
        self.encoders = nn.ModuleList([encoder] if encoder is not None else parts)
        self.index = [0] * len(parts) if encoder is not None else list(range(len(parts)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(b, t, sum(channels), H, W)`` -> ``(b, t, num_tokens, emb_dim)``."""
        if x.shape[2] != sum(self.channels):
            raise ValueError(f"expected {sum(self.channels)} channels, got {x.shape[2]}")
        inputs = x.split(self.channels, dim=2)
        parts = [self.encoders[i](p) for i, p in zip(self.index, inputs, strict=True)]
        if self.fusion is Fusion.TOKEN:
            return torch.cat(parts, dim=2)
        return torch.cat([z.expand(-1, -1, self.num_tokens, -1) for z in parts], dim=3)

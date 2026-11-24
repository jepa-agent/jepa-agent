"""Average pooling of any encoder's square token grid."""

import torch
from torch import nn

from jepa_agent.models.base import Encoder, Fusion
from jepa_agent.models.encoders.concat import ConcatEncoder


class GridPool(Encoder):
    """``encoder``'s tokens, a square ``grid x grid`` patch layout, average-pooled
    ``pool x pool``: ``(grid // pool)**2`` tokens of the same width. Parameter-free, so it
    trains (or stays frozen) with the encoder it wraps; ``num_tokens`` is final at
    construction like every encoder's, and ``grid`` reports the pooled side."""

    def __init__(self, encoder: Encoder, pool: int) -> None:
        super().__init__()
        grid = round(encoder.num_tokens**0.5)
        if grid * grid != encoder.num_tokens:
            raise ValueError(f"GridPool needs a square token grid, got {encoder.num_tokens} tokens")
        if len(encoder.modalities) != 1:
            # pooled tokens mix the modalities a fused encoder's split() would take apart
            raise ValueError(f"GridPool pools one modality, got {encoder.modalities}")
        inner = encoder  # a single-part ConcatEncoder passes its part's tokens through
        while isinstance(inner, ConcatEncoder) and len(inner.part_names) == 1:
            inner = inner.part_encoder(inner.part_names[0])
        if (
            isinstance(inner, ConcatEncoder)
            and inner.fusion is Fusion.TOKEN
            and len(inner.part_names) > 1
        ):
            # views one after the other are several grids, not one: pool each view instead
            raise ValueError(
                f"GridPool pools one token grid, but {list(inner.part_names)} follow one "
                "another: pool each part (ConcatEncoder(encoder=GridPool(...)))"
            )
        if pool < 1 or grid % pool:
            raise ValueError(f"pool {pool} does not divide the {grid}x{grid} token grid")
        self.encoder = encoder
        self.pool = pool
        self.grid = grid // pool
        self.emb_dim = encoder.emb_dim
        self.num_tokens = self.grid**2
        self.modalities = encoder.modalities
        self._in_grid = grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(b, t, ...)`` -> ``(b, t, (grid // pool)**2, emb_dim)``."""
        z = self.encoder(x)  # (b, t, grid**2, d), row-major
        b, t = z.shape[:2]
        maps = z.flatten(0, 1).unflatten(1, (self._in_grid, self._in_grid)).permute(0, 3, 1, 2)
        pooled = nn.functional.avg_pool2d(maps, self.pool)  # (b * t, d, grid, grid)
        return pooled.flatten(2).transpose(1, 2).unflatten(0, (b, t))

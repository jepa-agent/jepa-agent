"""Average pooling of any encoder's square token grid."""

import math

import torch
from torch import nn

from jepa_agent.models.base import Encoder
from jepa_agent.models.encoders.concat import ConcatEncoder, token_grids


class GridPool(Encoder):
    """``encoder``'s tokens, one square ``grid x grid`` patch layout
    (:func:`~jepa_agent.models.encoders.concat.token_grids`), average-pooled
    ``pool x pool``: ``(grid // pool)**2`` tokens of the same width, one square grid
    again. Parameter-free, so it trains (or stays frozen) with the encoder it wraps;
    ``num_tokens`` is final at construction like every encoder's, and ``grid`` reports
    the pooled side."""

    def __init__(self, encoder: Encoder, pool: int) -> None:
        super().__init__()
        if len(encoder.modalities) != 1:
            # pooled tokens mix the modalities a fused encoder's split() would take apart
            raise ValueError(f"GridPool pools one modality, got {encoder.modalities}")
        if isinstance(encoder, ConcatEncoder) and encoder.channels is None:
            raise ValueError(
                f"GridPool pools the tokens of one tensor, but its ConcatEncoder takes a dict "
                f"keyed by {list(encoder.part_names)}; give it channels"
            )
        grids = token_grids(encoder)
        if not grids:
            raise ValueError(f"GridPool needs a square token grid, got {encoder.num_tokens} tokens")
        if len(grids) > 1:
            # views one after the other are several grids, not one: pool each view instead
            raise ValueError(
                f"GridPool pools one token grid, but the encoder's tokens are {len(grids)} grids "
                f"of {list(grids)} tokens: pool each part (ConcatEncoder(encoder=GridPool(...)))"
            )
        grid = math.isqrt(grids[0])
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

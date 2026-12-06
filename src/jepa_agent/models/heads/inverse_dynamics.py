"""Action readout from pairs of mean-pooled visual token grids."""

from collections.abc import Mapping

import torch
from torch import nn

from jepa_agent.models.base import Head, Modality


class InverseDynamicsHead(Head):
    """Two linear layers over consecutive visual latents (b, frames, tokens, width).

    Mean pooling is over tokens independently for each frame; concatenating the
    two pooled vectors preserves their order. No normalization or BatchNorm.
    """

    def __init__(
        self, emb_dim: int, action_dim: int, hidden_dim: int = 512, trainable: bool = True
    ):
        super().__init__(trainable=trainable)
        if min(emb_dim, action_dim, hidden_dim) <= 0:
            raise ValueError("inverse dynamics dimensions must be positive")
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        pairs = z[Modality.VISUAL]
        if pairs.ndim != 4 or pairs.shape[1] < 2:
            raise ValueError("inverse dynamics expects (batch, frames >= 2, tokens, width)")
        pooled = pairs.mean(dim=-2)
        return self.mlp(torch.cat((pooled[:, :-1], pooled[:, 1:]), dim=-1))

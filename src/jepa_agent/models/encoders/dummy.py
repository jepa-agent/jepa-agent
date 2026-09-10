"""Pass-through encoder for state-only ablations."""

from typing import Any

import torch
from torch import nn

from jepa_agent.models.base import Encoder


class DummyEncoder(Encoder):
    """Returns the input vector as a single token; ``emb_dim`` mirrors the state dim."""

    def __init__(self, emb_dim: int, **kwargs: Any) -> None:
        super().__init__()
        self.name = "dummy"
        self.emb_dim = emb_dim
        self.num_tokens = 1
        self.fc = nn.Linear(emb_dim, 1)  # unused; keeps the module non-empty

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, num_features) -> (b, t, 1, num_features)."""
        return x.unsqueeze(2)

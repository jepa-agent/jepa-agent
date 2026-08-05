"""Pass-through encoder for state-only ablations."""

from typing import Any

import torch
from torch import nn

from jepa_agent.models.encoders.base import last_child_parameters


class DummyEncoder(nn.Module):
    """Returns the input as a single token; ``emb_dim`` mirrors the state dim."""

    def __init__(self, emb_dim: int, **kwargs: Any) -> None:
        super().__init__()
        self.name = "dummy"
        self.latent_ndim = 1
        self.emb_dim = emb_dim
        self.patch_size: int | None = None
        self.fc = nn.Linear(emb_dim, 1)  # unused; keeps the module non-empty

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        return last_child_parameters(self, last_layer_only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1)  # (b, 1, num_features)

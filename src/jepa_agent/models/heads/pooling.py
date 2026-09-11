"""Pooling heads: visual tokens ``(b, t, p, d)`` -> one global vector per frame."""

from collections.abc import Mapping

import torch
from torch import nn

from jepa_agent.models.base import Head, Modality


class AvgPoolHead(Head):
    """Mean over tokens -> ``(b, t, d)``."""

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        return z[Modality.VISUAL].mean(dim=2)


class FlattenPoolHead(Head):
    """Concatenate tokens -> ``(b, t, p * d)``."""

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        return z[Modality.VISUAL].flatten(2)


class MLPPoolHead(Head):
    """Concatenate tokens, then MLP + LayerNorm -> ``(b, t, out_dim)``.

    The straightening paper's ``agg_type=mlp`` head. Dims are explicit so the
    head is built from config alone: ``num_tokens`` and ``in_dim`` are the
    visual encoder's token count and width.
    """

    def __init__(
        self,
        *,
        num_tokens: int,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__(trainable=trainable)
        hidden = hidden_dim if hidden_dim is not None else 4 * out_dim
        self.num_tokens = num_tokens
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mlp = nn.Sequential(
            nn.Linear(num_tokens * in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        tokens = z[Modality.VISUAL]
        if tokens.shape[2] != self.num_tokens or tokens.shape[3] != self.in_dim:
            raise ValueError(
                f"MLPPoolHead was sized for {self.num_tokens}x{self.in_dim} visual tokens, "
                f"got {tokens.shape[2]}x{tokens.shape[3]}"
            )
        return self.norm(self.mlp(tokens.flatten(2)))

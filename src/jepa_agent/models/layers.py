"""Shared MLP blocks, from TD-MPC2's ``common/layers.py``: the LayerNorm+Mish
:class:`NormedLinear`, the two-hidden-layer :func:`mlp`, and the
truncated-normal :func:`weight_init`. Used by TD-MPC2's encoder and value heads
and by :class:`~jepa_agent.models.predictors.MLPPredictor`; layers only TD-MPC2
uses live with it (:mod:`jepa_agent.models.tdmpc2.encoders`).
"""

import torch
from torch import nn


class NormedLinear(nn.Linear):
    """Linear -> dropout (optional) -> LayerNorm -> activation (Mish default)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        act: nn.Module | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish()
        self.dropout = nn.Dropout(dropout) if dropout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.act(self.ln(x))


def mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    out_act: nn.Module | None = None,
    dropout: float = 0.0,
) -> nn.Sequential:
    """The two-hidden-layer MLP used by every head (dropout on the first
    layer only). ``out_act=None`` leaves a plain linear output; with an
    ``out_act`` the final layer is a NormedLinear, so the activation sees
    LayerNormed features (the original design)."""
    layers: list[nn.Module] = [
        NormedLinear(in_dim, hidden_dim, dropout=dropout),
        NormedLinear(hidden_dim, hidden_dim),
    ]
    if out_act is not None:
        layers.append(NormedLinear(hidden_dim, out_dim, act=out_act))
    else:
        layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def weight_init(module: nn.Module) -> None:
    """The original initialization: truncated-normal linear weights, zero biases."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

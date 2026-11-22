"""A per-step MLP predictor: TD-MPC2's latent dynamics as a repo :class:`Predictor`."""

import torch
from torch import nn

from jepa_agent.models.base import Predictor
from jepa_agent.models.layers import mlp, weight_init


class MLPPredictor(Predictor):
    """One MLP step over the flattened tokens and action tokens.

    ``num_hist = num_pred = 1``: output ``t`` depends on inputs ``t`` only, so it
    is causal by construction. ``out_act`` (TD-MPC2's SimNorm) makes the last
    layer a ``NormedLinear`` so the activation sees LayerNormed features. Built
    like every predictor from the encoder's ``num_tokens`` / ``dim`` and the
    action tokenizer's ``action_emb_dim``.
    """

    num_hist = 1
    num_pred = 1

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        action_emb_dim: int,
        mlp_dim: int = 512,
        out_act: nn.Module | None = None,
        num_action_tokens: int = 1,
    ) -> None:
        super().__init__()
        self.num_tokens, self.dim = num_tokens, dim
        self.net = mlp(
            num_tokens * dim + num_action_tokens * action_emb_dim,
            mlp_dim,
            num_tokens * dim,
            out_act=out_act,
        )
        self.apply(weight_init)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """``z (b, t, p, d)`` + ``a (b, t, p_a, d_a)`` -> ``(b, t, p, d)`` one step ahead."""
        b, t = z.shape[:2]
        x = torch.cat([z.flatten(2), a.flatten(2)], dim=-1)
        return self.net(x).view(b, t, self.num_tokens, self.dim)

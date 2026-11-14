"""Inverse dynamics on consecutive online visual latents and dataset actions."""

from typing import ClassVar

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import Loss, LossContext


class InverseDynamicsMSE(Loss):
    """Predict act[:, t] from online z_t and z_{t+1}, with gradients to both frames.

    hidden_dim sizes the automatically constructed two-layer head. Actions use
    the same normalized blocks as the predictor, including concatenated steps
    when the dataset uses frameskip. Only predictor.num_pred=1 is supported.
    """

    params: ClassVar[tuple[str, ...]] = ("hidden_dim",)
    modality = Modality.VISUAL

    def __init__(
        self, *, weight: float = 1.0, hidden_dim: int = 512, head: str = "inverse_dynamics"
    ):
        super().__init__(weight=weight)
        self.head: str = head
        self.hidden_dim = hidden_dim

    def forward(self, ctx: LossContext) -> torch.Tensor:
        n = ctx.z_pred.shape[1]
        if ctx.z.shape[1] != n + 1:
            raise ValueError("inverse dynamics requires predictor.num_pred=1")
        visual = ctx.z_split[Modality.VISUAL]
        pairs = torch.stack((visual[:, :n], visual[:, 1 : n + 1]), dim=2).flatten(0, 1)
        predicted = ctx.heads[self.head]({Modality.VISUAL: pairs}).reshape(ctx.z.shape[0], n, -1)
        target = ctx.act[:, :n]
        if predicted.shape != target.shape:
            raise ValueError("inverse dynamics output must match the predictor action block")
        return F.mse_loss(predicted, target)

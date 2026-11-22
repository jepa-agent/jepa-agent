"""Inverse dynamics on consecutive online visual latents and dataset actions."""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import Loss, LossContext


class InverseDynamicsMSE(Loss):
    """Predict act[:, t] from online z_t and z_{t+1}, with gradients to both frames.

    The named head is declared under ``model.heads``. Actions use
    the same normalized blocks as the predictor, including concatenated steps
    when the dataset uses frameskip. Only predictor.num_pred=1 is supported.
    """

    modality = Modality.VISUAL

    def __init__(self, *, weight: float = 1.0, head: str = "inverse_dynamics"):
        super().__init__(weight=weight)
        self.head: str = head

    def forward(self, ctx: LossContext) -> torch.Tensor:
        n = ctx.z_pred.shape[1]
        if ctx.z.shape[1] != n + 1:
            raise ValueError("inverse dynamics requires predictor.num_pred=1")
        visual = ctx.z_split[Modality.VISUAL]
        predicted = ctx.heads[self.head]({Modality.VISUAL: visual})  # (batch, n, action block)
        target = ctx.act[:, :n]
        if predicted.shape != target.shape:
            raise ValueError("inverse dynamics output must match the predictor action block")
        return F.mse_loss(predicted, target)

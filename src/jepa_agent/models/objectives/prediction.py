"""The 1-step latent prediction term."""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import LatentSource, Loss, LossContext, TargetMode


def prediction_mse(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """The 1-step latent prediction MSE, shared by training and test-time adaptation."""
    return F.mse_loss(z_pred, z_tgt)


class PredMSE(Loss):
    """MSE between the one-step predictions and their targets.

    The source is always ``z_pred`` and is never detached: that side trains
    the predictor. ``target`` decides how the target side is built and whether
    gradient flows through it (``SG`` detaches). With ``modality`` set, the
    term scores one stream of the split views instead of the fused latent
    (typically at weight 0, for monitoring).
    """

    source = LatentSource.Z_PRED
    target: TargetMode

    def __init__(
        self,
        *,
        target: TargetMode | str = TargetMode.ONLINE,
        modality: Modality | str | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.target = TargetMode(target)
        if self.target is TargetMode.EMA:
            raise NotImplementedError(
                "TargetMode.EMA: the EMA target encoder is not implemented yet"
            )
        self.modality = None if modality is None else Modality(modality)

    def forward(self, ctx: LossContext) -> torch.Tensor:
        if self.modality is None:
            z_pred, z_tgt = ctx.z_pred, ctx.z_tgt
        else:
            z_pred, z_tgt = ctx.z_pred_split[self.modality], ctx.z_tgt_split[self.modality]
        if self.target is TargetMode.SG:
            z_tgt = z_tgt.detach()
        return prediction_mse(z_pred, z_tgt)

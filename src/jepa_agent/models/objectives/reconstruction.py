"""Pixel reconstruction through a decoder head."""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import LatentSource, Loss, LossContext


class ReconMSE(Loss):
    """Pixel MSE of a decoder head's output against the observed frames.

    ``source`` picks the latent decoded: ``Z`` reconstructs every frame,
    ``Z_PRED`` decodes the predictions and scores them against the frames they
    predict. ``detach`` (default) cuts the latent from the graph so the
    reconstruction trains the head only and never shapes the representation.
    """

    def __init__(
        self,
        *,
        head: str = "decoder",
        source: LatentSource | str = LatentSource.Z,
        target: Modality | str = Modality.VISUAL,
        detach: bool = True,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.head = head
        self.source = LatentSource(source)
        self.target = Modality(target)
        self.detach = detach

    def forward(self, ctx: LossContext) -> torch.Tensor:
        z = ctx.z_pred_split if self.source is LatentSource.Z_PRED else ctx.z_split
        if self.detach:
            z = {m: v.detach() for m, v in z.items()}
        assert self.head is not None
        recon = ctx.heads[self.head](z)  # (b, t', 3, H, W)
        tgt = ctx.obs[self.target][:, -recon.shape[1] :]
        return F.mse_loss(recon, tgt)

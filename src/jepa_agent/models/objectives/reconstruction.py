"""Pixel reconstruction through a decoder head."""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import LatentSource, Loss, LossContext


class ReconMSE(Loss):
    """Pixel MSE of a decoder head's output against the observed frames.

    ``source`` picks the latent decoded: ``Z`` reconstructs every frame,
    ``Z_PRED`` decodes the predictions and scores them against the frames they
    predict. ``modality`` is the observed stream the decoded frames are scored
    against; the target is ground truth, so there is no ``target`` mode.
    ``detach`` (default) cuts the latent from the graph so the reconstruction
    trains the head only and never shapes the representation. ``detach`` is
    separate from the head's ``trainable`` flag: one says whether this loss
    reaches the encoder, the other whether the head itself trains.
    """

    head: str
    modality: Modality

    def __init__(
        self,
        *,
        head: str = "decoder",
        source: LatentSource | str = LatentSource.Z,
        modality: Modality | str = Modality.VISUAL,
        detach: bool = True,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.head = head
        self.source = LatentSource(source)
        self.modality = Modality(modality)
        self.detach = detach

    def forward(self, ctx: LossContext) -> torch.Tensor:
        z = ctx.z_pred_split if self.source is LatentSource.Z_PRED else ctx.z_split
        if self.detach:
            z = {m: v.detach() for m, v in z.items()}
        recon = ctx.heads[self.head](z)  # (b, t', views * 3, H, W)
        tgt = ctx.obs[self.modality][:, -recon.shape[1] :]
        return F.mse_loss(recon, tgt)

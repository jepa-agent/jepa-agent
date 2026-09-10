"""The loss terms. Each is a few lines over a :class:`LossContext`.

Reference math (VICReg variance/covariance, cosine curvature) is kept verbatim
from the original codebase so parity tests can pin it.
"""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.training.losses.objective import LatentSource, Loss, LossContext, TargetMode


def prediction_mse(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """The 1-step latent prediction MSE, shared by training and test-time adaptation."""
    return F.mse_loss(z_pred, z_tgt)


class PredMSE(Loss):
    """MSE between the one-step predictions and their targets.

    ``target`` decides where the target comes from and whether gradient flows
    through it (``SG`` detaches). With ``modality`` set, the term scores one
    stream of the split views instead of the fused latent (typically at
    weight 0, for monitoring).
    """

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


class Var(Loss):
    """VICReg variance term on the fused latent, all frames."""

    @staticmethod
    def value(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        std_x = torch.sqrt(x.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1 - std_x))

    def forward(self, ctx: LossContext) -> torch.Tensor:
        return self.value(ctx.z)


class Covar(Loss):
    """VICReg covariance term on the fused latent, all frames."""

    @staticmethod
    def value(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        _, d = x.shape
        x = x - x.mean(dim=0)
        cov_x = (x.T @ x) / (x.shape[0] - 1)
        n = cov_x.shape[0]
        off_diag = cov_x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
        return off_diag.pow(2).sum() / d

    def forward(self, ctx: LossContext) -> torch.Tensor:
        return self.value(ctx.z)


def cos_curvature(
    features: torch.Tensor, eps: float = 1e-6, step_thresh: float = 1e-6
) -> torch.Tensor:
    """Mean ``1 - cos`` between successive temporal differences of ``features``
    ``(b, T, ..., d)``, skipping (near-)stationary steps whose direction is noise."""
    if features.shape[1] < 3:
        raise ValueError(
            "Features must have at least 3 frames for curvature calculation, "
            f"got {features.shape[1]}"
        )
    v1 = features[:, 1:-1] - features[:, :-2]
    v2 = features[:, 2:] - features[:, 1:-1]
    cos = F.cosine_similarity(v1, v2, dim=-1, eps=eps)
    loss = 1.0 - cos
    if step_thresh > 0:
        mask = (v1.norm(dim=-1) > step_thresh) & (v2.norm(dim=-1) > step_thresh)
        loss = loss[mask]
    return loss.mean()


class Curv(Loss):
    """Temporal-straightening curvature penalty on the visual latents.

    Without a head, curvature is taken per visual token; with ``head`` (a
    pooling head such as ``MLPPoolHead``) it is taken on the pooled global
    feature, the paper's ``aggcos``. Gradient reaches the encoder either way.
    """

    def __init__(self, *, head: str | None = None, weight: float = 1.0) -> None:
        super().__init__(weight=weight)
        self.head = head

    def forward(self, ctx: LossContext) -> torch.Tensor:
        if self.head is None:
            return cos_curvature(ctx.z_split[Modality.VISUAL])
        return cos_curvature(ctx.heads[self.head](ctx.z_split))

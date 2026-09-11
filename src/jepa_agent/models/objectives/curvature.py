"""Temporal straightening: a curvature penalty on latent trajectories."""

import torch
import torch.nn.functional as F

from jepa_agent.models.base import Modality
from jepa_agent.models.objectives.base import Loss, LossContext


def cos_curvature(
    features: torch.Tensor, eps: float = 1e-6, step_thresh: float = 1e-6
) -> torch.Tensor:
    """Mean ``1 - cos`` between successive temporal differences of ``features``
    ``(b, T, ..., d)``, skipping (near-)stationary steps whose direction is noise.
    A batch in which every step is stationary contributes 0, not NaN."""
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
        return (loss * mask).sum() / mask.sum().clamp(min=1)
    return loss.mean()


class Curv(Loss):
    """Curvature penalty on the visual latents.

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

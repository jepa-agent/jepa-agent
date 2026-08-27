"""Pluggable regularizers added to the world-model training loss.

Each regularizer receives a :class:`LossContext` and returns an already-weighted
loss plus unweighted components for logging. They are composed as a dict on the
world model (hydra: ``model/regularizer@model.regularizers.<name>``), so enabling,
disabling, or adding an anti-collapse technique is a config change.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from jepa_agent.models.conditioning import ActionConditioner
    from jepa_agent.models.jepa_wm import JEPAWorldModel


@dataclass
class LossContext:
    """Everything a regularizer may look at for one training step."""

    z: torch.Tensor
    """(b, T, p, d) concatenated latents for ALL frames (history + prediction)."""

    z_pred: torch.Tensor | None
    """(b, num_hist, p, d) predictor output; None when the model has no predictor."""

    z_tgt: torch.Tensor | None
    """Targets as built by the model's target strategy (detached or not)."""

    conditioner: "ActionConditioner"
    model: "JEPAWorldModel"
    """Escape hatch for structural access (e.g. ``model.encoder.agg``)."""


class RegularizerOutput(NamedTuple):
    loss: torch.Tensor
    """Already weighted; added to the total training loss as-is."""

    logs: dict[str, torch.Tensor]
    """Unweighted components, keyed without the regularizer-name prefix."""


class Regularizer(nn.Module, ABC):
    """Base class; ``nn.Module`` so regularizers ride along in an ``nn.ModuleDict``
    (device placement, future learnable state)."""

    @abstractmethod
    def forward(self, ctx: LossContext) -> RegularizerOutput: ...


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class VICReg(Regularizer):
    """Variance + covariance terms of VICReg on the encoder output.

    Applied to the visual+proprio dims of ``z`` over all frames. There is no
    invariance term: the prediction loss plays that role.
    """

    def __init__(self, std_coeff: float = 10.0, cov_coeff: float = 1.0) -> None:
        super().__init__()
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)

    @staticmethod
    def std_loss(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        std_x = torch.sqrt(x.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1 - std_x))

    @staticmethod
    def cov_loss(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        _, d = x.shape
        x = x - x.mean(dim=0)
        cov_x = (x.T @ x) / (x.shape[0] - 1)
        return _off_diagonal(cov_x).pow(2).sum() / d

    def forward(self, ctx: LossContext) -> RegularizerOutput:
        z_in = ctx.conditioner.visual_proprio(ctx.z)
        std = self.std_loss(z_in)
        cov = self.cov_loss(z_in)
        loss = std * self.std_coeff + cov * self.cov_coeff
        return RegularizerOutput(loss=loss, logs={"std": std, "cov": cov})


class Curvature(Regularizer):
    """Temporal-straightening curvature penalty on visual latents.

    ``mode="cos"`` takes finite differences on patch features directly;
    ``mode="aggcos"`` first pools tokens through ``encoder.agg``.
    """

    def __init__(self, mode: Literal["cos", "aggcos"] = "cos", weight: float = 1.0) -> None:
        super().__init__()
        if mode not in ("cos", "aggcos"):
            raise ValueError(f"Unknown curvature mode '{mode}'. Use 'cos' or 'aggcos'.")
        self.mode = mode
        self.weight = float(weight)

    @staticmethod
    def _cos_curvature(
        v1: torch.Tensor,
        v2: torch.Tensor,
        eps: float = 1e-6,
        step_thresh: float = 1e-6,
    ) -> torch.Tensor:
        cos = F.cosine_similarity(v1, v2, dim=-1, eps=eps)
        loss = 1.0 - cos
        if step_thresh > 0:
            # mask out (near-)stationary steps whose direction is noise
            mask = (v1.norm(dim=-1) > step_thresh) & (v2.norm(dim=-1) > step_thresh)
            loss = loss[mask]
        return loss.mean()

    def total_curvature(self, features: torch.Tensor, model: "JEPAWorldModel") -> torch.Tensor:
        if features.shape[1] < 3:
            raise ValueError(
                "Features must have at least 3 frames for curvature calculation, "
                f"got {features.shape[1]}"
            )
        if self.mode == "aggcos":
            encoder: Any = model.encoder
            if not hasattr(encoder, "agg"):
                raise ValueError("curvature mode 'aggcos' requires encoder.agg().")
            b, t, p, d = features.shape
            tokens = features.reshape(b * t, p, d)
            z = encoder.agg(tokens).reshape(b, t, -1)
            v1 = z[:, 1:-1] - z[:, :-2]
            v2 = z[:, 2:] - z[:, 1:-1]
        else:
            v1 = features[:, 1:-1] - features[:, :-2]
            v2 = features[:, 2:] - features[:, 1:-1]
        return self._cos_curvature(v1, v2)

    def forward(self, ctx: LossContext) -> RegularizerOutput:
        curvature = self.total_curvature(ctx.conditioner.visual(ctx.z), ctx.model)
        return RegularizerOutput(loss=curvature * self.weight, logs={"curv": curvature})

"""The VICReg variance and covariance terms, on the fused latent over all frames.

There is no invariance term: the prediction loss plays that role. The math is
kept verbatim from the original codebase so parity tests can pin it.
"""

import torch
import torch.nn.functional as F

from jepa_agent.models.objectives.base import Loss, LossContext


class Var(Loss):
    """Hinge on the per-dimension standard deviation (legacy ``std_coeff`` = weight)."""

    @staticmethod
    def value(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        std_x = torch.sqrt(x.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1 - std_x))

    def forward(self, ctx: LossContext) -> torch.Tensor:
        return self.value(ctx.z)


class Covar(Loss):
    """Squared off-diagonal covariance (legacy ``cov_coeff`` = weight)."""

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

"""Legacy VICReg terms and squared variance floors with optional slow channels.

Prediction supplies the invariance loss. ``Var`` and ``Covar`` retain their
legacy arithmetic; ``VarianceFloor`` implements the SVReg and VICReg presets.
"""

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from jepa_agent.models.objectives.base import Loss, LossContext
from jepa_agent.models.objectives.sigreg import _unit_directions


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


@dataclass(frozen=True)
class VarianceFloorConfig:
    """Squared mean floor on a batch population, with optional slow channels."""

    form: str = "per-dim"
    threshold: float = 1.0
    std: str = "torch-std"
    epsilon: float = 0.0
    num_slices: int = 128
    slice_seed: int = 20260915
    slow_groups: int = 0
    slow_blocks: int = 0
    slow_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.form not in ("per-dim", "sliced"):
            raise ValueError("form must be per-dim or sliced")
        if self.std not in ("torch-std", "sqrt-var"):
            raise ValueError("std must be torch-std or sqrt-var")
        if self.std == "sqrt-var" and not self.epsilon > 0:
            # sqrt(var) has an infinite gradient at zero variance
            raise ValueError("std=sqrt-var needs epsilon > 0")
        for name in ("threshold", "epsilon", "slow_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if type(self.num_slices) is not int or self.num_slices < 1:
            raise ValueError("num_slices must be a positive integer")
        if type(self.slice_seed) is not int:
            raise ValueError("slice_seed must be an integer")
        for name in ("slow_groups", "slow_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.slow_blocks:
            if not 0 < self.slow_blocks <= self.slow_groups or self.slow_groups < 2:
                raise ValueError("slow_blocks needs slow_groups >= 2 and blocks <= groups")
            if self.slow_weight == 0:
                raise ValueError("slow_blocks and slow_weight must be set together")
        elif self.slow_groups or self.slow_weight:
            raise ValueError("slow_groups and slow_weight need slow_blocks")


def variance_floor(
    z: torch.Tensor, config: VarianceFloorConfig, *, optimizer_step: int = 0
) -> torch.Tensor:
    """Score batch/frame/token samples in float32 using centered sample std.

    Under DDP, floor and slow statistics use only the local rank's samples.
    No population statistics are gathered or reduced across ranks.
    """
    if z.numel() == 0:
        raise ValueError("variance floor needs at least one latent")
    x = z.reshape(-1, z.shape[-1])
    if x.shape[0] < 2:
        raise ValueError("variance floor needs at least two latent samples")
    if config.slow_blocks:
        if z.ndim != 4 or z.shape[1] < 2 or z.shape[-2] != 1:
            raise ValueError("slow blocks need (batch, frames>=2, 1, channels)")
        if z.shape[-1] % config.slow_groups:
            raise ValueError("slow_groups must divide the latent width")
    with torch.autocast(device_type=z.device.type, enabled=False):
        values = x.float()
        if config.form == "sliced":
            directions = _unit_directions(
                values.shape[-1],
                num_slices=config.num_slices,
                seed=config.slice_seed + int(optimizer_step),
                device=values.device,
            )
            values = values @ directions
        std = (
            torch.sqrt(values.var(dim=0) + config.epsilon)
            if config.std == "sqrt-var"
            else torch.std(values, dim=0)
        )
        floor = F.relu(config.threshold - std).square().mean()
        if config.slow_blocks:
            width = z.shape[-1] // config.slow_groups
            slow = z.float()[..., -config.slow_blocks * width :]
            slow = slow.reshape(z.shape[0], z.shape[1], config.slow_blocks, width)
            step = (slow[:, 1:] - slow[:, :-1]).square().sum(-1).mean(dim=(0, 1))
            var = slow.reshape(-1, config.slow_blocks, width).var(dim=0).sum(-1)
            floor = floor + config.slow_weight * (step / (2 * var + 1e-6)).mean()
        return floor


class VarianceFloor(Loss):
    """Squared mean variance floor; slow_weight multiplies the normalized slow term."""

    params: ClassVar[tuple[str, ...]] = (
        "form",
        "threshold",
        "std",
        "epsilon",
        "num_slices",
        "slice_seed",
        "slow_groups",
        "slow_blocks",
        "slow_weight",
    )

    def __init__(
        self,
        *,
        form: str = "per-dim",
        threshold: float = 1.0,
        std: str = "torch-std",
        epsilon: float = 0.0,
        num_slices: int = 128,
        slice_seed: int = 20260915,
        slow_groups: int = 0,
        slow_blocks: int = 0,
        slow_weight: float = 0.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.config = VarianceFloorConfig(
            form=form,
            threshold=threshold,
            std=std,
            epsilon=epsilon,
            num_slices=num_slices,
            slice_seed=slice_seed,
            slow_groups=slow_groups,
            slow_blocks=slow_blocks,
            slow_weight=slow_weight,
        )

    def forward(self, ctx: LossContext) -> torch.Tensor:
        return variance_floor(ctx.z, self.config, optimizer_step=ctx.optimizer_step)

"""SIGReg: the sketched isotropic-Gaussian regularizer of LeJEPA.

A faithful port of the public reference implementation (Balestriero & LeCun,
2025, arXiv:2511.08544; ``rbalestr-lab/lejepa``): project the latents onto
``num_slices`` random unit-norm directions and, per slice, integrate
``|phi_emp(t) - exp(-t^2/2)|^2`` over ``t in [0, t_max]`` with an
``num_points``-point trapezoidal rule under the ``exp(-t^2/2)`` integration
weight, the negative-``t`` half folded into doubled interior weights.  The
statistic enforces zero mean and unit variance along every slice, so no
separate mean or variance term accompanies it.

Projection directions are redrawn on every training forward through an
internal step counter (evaluation freezes the counter, scoring the next
training step's slices); the counter is a buffer, so it checkpoints with the
objective.  The reference instead redraws on every call from the global RNG;
seeding each step deterministically from ``slice_seed`` is a port choice, so
runs are reproducible across devices.  With ``width_scaled`` the value is
divided by the representation width; the default reproduces the reference
value exactly.  Under an initialized process group the characteristic-function
means are reduced across ranks before squaring and the count is the global
one, so every rank scores the concatenated population, as the reference does.
"""

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from jepa_agent.models.objectives.base import Loss, LossContext


def _unit_directions(
    width: int, *, num_slices: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Unit Gaussian directions without reading or advancing global Torch RNG."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    directions = torch.randn(
        width, num_slices, generator=generator, dtype=torch.float32, device="cpu"
    )
    directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return directions.to(device=device)


@dataclass(frozen=True)
class SigRegConfig:
    """Axes of the Epps--Pulley statistic."""

    num_slices: int = 256
    num_points: int = 17
    t_max: float = 3.0
    slice_seed: int = 0
    width_scaled: bool = False
    per_frame: bool = False

    def __post_init__(self) -> None:
        if self.num_slices <= 0:
            raise ValueError(f"num_slices must be positive, got {self.num_slices}")
        if self.num_points < 2:
            raise ValueError(
                f"num_points must be at least 2 for the trapezoidal rule, got {self.num_points}"
            )
        if self.t_max <= 0:
            raise ValueError(f"t_max must be positive, got {self.t_max}")


def _world_size() -> int:
    """The world size under an initialized process group, else 1."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return 1
    return torch.distributed.get_world_size()


class _AllReduce(torch.autograd.Function):
    """SUM all-reduce whose backward SUM-all-reduces the incoming gradient; replaces
    the deprecated torch.distributed.nn.functional.all_reduce."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:
        reduced = tensor.clone()
        torch.distributed.all_reduce(reduced)
        return reduced

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor]:
        reduced = grad_output.clone()
        torch.distributed.all_reduce(reduced)
        return (reduced,)


def sigreg_epps_pulley(z: torch.Tensor, config: SigRegConfig, *, step: int = 0) -> torch.Tensor:
    """Evaluate the Epps--Pulley statistic on one latent population.

    Statistics and random projections are float32 even when the surrounding
    training step uses bf16 autocast.  The returned value remains attached to
    ``z`` so this term always trains the encoder.  Under a process group of
    more than one rank, ``z`` is that rank's shard of the batch and the
    per-slice characteristic-function means are reduced across ranks before
    squaring, with the global sample count, so every rank scores the whole
    population.

    With ``config.per_frame``, ``z (b, t, ..., d)`` is ``t`` populations, one
    per frame (``b`` times any token axes), and the value is the mean of their
    statistics (LeWM's per-step SIGReg).
    """
    if config.per_frame:
        if z.ndim < 3:
            raise ValueError(f"per_frame SIGReg needs (b, t, ..., d) latents, got {tuple(z.shape)}")
        return torch.stack([_statistic(z[:, i], config, step) for i in range(z.shape[1])]).mean()
    return _statistic(z, config, step)


def _statistic(z: torch.Tensor, config: SigRegConfig, step: int) -> torch.Tensor:
    x = z.reshape(-1, z.shape[-1])
    n: int | torch.Tensor = x.shape[0]
    count: torch.Tensor | None = None
    if _world_size() > 1:
        # Reduce the count before the minimum checks so every rank validates
        # the same global count and takes the same branch, instead of one rank
        # raising on its local shard while the others wait in the collectives
        # below; the count is float32 whatever the shard's dtype, so large
        # populations stay exact.
        count = x.new_tensor(n, dtype=torch.float32)
        torch.distributed.all_reduce(count)
        n = count
    if int(n) == 0:
        raise ValueError("SIGReg needs at least one latent")
    if int(n) < 2:
        raise ValueError("SIGReg needs at least two latent samples")

    with torch.autocast(device_type=z.device.type, enabled=False):
        x32 = x.float()
        width = x32.shape[-1]
        directions = _unit_directions(
            width,
            num_slices=config.num_slices,
            seed=config.slice_seed + int(step),
            device=x32.device,
        )
        projections = x32 @ directions  # (n, num_slices)
        t_grid = torch.linspace(0.0, config.t_max, config.num_points, device=x32.device)
        dt = config.t_max / (config.num_points - 1)
        phi = torch.exp(-0.5 * t_grid * t_grid)
        weights = torch.full((config.num_points,), 2.0 * dt, device=x32.device)
        weights[0] = dt
        weights[-1] = dt
        weights = weights * phi
        xt = projections.unsqueeze(-1) * t_grid  # (n, num_slices, num_points)
        cos, sin = xt.cos(), xt.sin()
        if count is not None:
            # Directions are identical across ranks (seeded by the step), so
            # reducing the count-weighted sums gives the global means; the
            # differentiable all-reduce keeps the gradient attached.
            cos_mean = _AllReduce.apply(cos.sum(dim=0)) / count
            sin_mean = _AllReduce.apply(sin.sum(dim=0)) / count
        else:
            cos_mean = cos.mean(dim=0)
            sin_mean = sin.mean(dim=0)
        err = (cos_mean - phi).pow(2) + sin_mean.pow(2)
        ep = n * (err * weights).sum(-1)  # (num_slices,)
        value = ep.mean()
        return value / width if config.width_scaled else value


# The reference values, defined once on the config; SigReg's constructor defaults read them.
_DEFAULTS = SigRegConfig()


class SigReg(Loss):
    """SIGReg term over the batch latents, redrawing slices every training forward."""

    params: ClassVar[tuple[str, ...]] = (
        "num_slices",
        "num_points",
        "t_max",
        "slice_seed",
        "width_scaled",
        "per_frame",
    )

    config: SigRegConfig
    global_step: torch.Tensor

    def __init__(
        self,
        *,
        num_slices: int = _DEFAULTS.num_slices,
        num_points: int = _DEFAULTS.num_points,
        t_max: float = _DEFAULTS.t_max,
        slice_seed: int = _DEFAULTS.slice_seed,
        width_scaled: bool = _DEFAULTS.width_scaled,
        per_frame: bool = _DEFAULTS.per_frame,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.config = SigRegConfig(
            num_slices=num_slices,
            num_points=num_points,
            t_max=t_max,
            slice_seed=slice_seed,
            width_scaled=width_scaled,
            per_frame=per_frame,
        )
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))

    def forward(self, ctx: LossContext) -> torch.Tensor:
        step = int(self.global_step.item())
        if self.training:
            self.global_step += 1
        return sigreg_epps_pulley(ctx.z, self.config, step=step)

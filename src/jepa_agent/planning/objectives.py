"""Planning objectives: distances between predicted and goal latents.

An objective maps (z_obs_pred, z_obs_tgt) trajectory dicts to a per-sample loss
``(B,)``. ``OBJECTIVES`` registers the built-in modes; adding a new objective is
one registry entry plus a config under ``configs/objective/``.
"""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

ObjectiveFn = Callable[..., torch.Tensor]
"""(z_obs_pred, z_obs_tgt, step=None) -> per-sample loss (B,).

Both arguments are trajectory dicts {"visual": (B, T, *D), "proprio": (B, T, *D)}; "proprio"
is absent (or None) for a model without a proprio encoder.
"""

_metric = nn.MSELoss(reduction="none")


def _proprio_or_zero(
    loss_visual: torch.Tensor,
    z_obs_pred: dict[str, torch.Tensor | None],
    z_obs_tgt: dict[str, torch.Tensor | None],
    slicer: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Proprio term of an objective; zero when proprio is ablated (key absent or None)."""
    pred, tgt = z_obs_pred.get("proprio"), z_obs_tgt.get("proprio")
    if pred is None or tgt is None:
        return torch.zeros_like(loss_visual)
    return slicer(pred, tgt)


def objective_last(alpha: float, base: float) -> ObjectiveFn:
    """MSE against the goal on the last predicted frame only."""

    def objective_fn_last(z_obs_pred, z_obs_tgt, step=None):
        loss_visual = _metric(z_obs_pred["visual"][:, -1:], z_obs_tgt["visual"]).mean(
            dim=tuple(range(1, z_obs_pred["visual"].ndim))
        )
        loss_proprio = _proprio_or_zero(
            loss_visual,
            z_obs_pred,
            z_obs_tgt,
            lambda pred, tgt: _metric(pred[:, -1:], tgt).mean(dim=tuple(range(1, pred.ndim))),
        )
        return loss_visual + alpha * loss_proprio

    return objective_fn_last


def objective_all(alpha: float, base: float) -> ObjectiveFn:
    """Exponentially weighted MSE over all predicted frames (weights ``base**t``)."""

    def objective_fn_all(z_obs_pred, z_obs_tgt, step=None, coeffs=None):
        if coeffs is None:
            coeffs = np.array(
                [base**i for i in range(z_obs_pred["visual"].shape[1])], dtype=np.float32
            )
            coeffs = torch.tensor(coeffs / np.sum(coeffs)).to(z_obs_pred["visual"].device)
        else:
            coeffs = coeffs.to(z_obs_pred["visual"].device)

        loss_visual = _metric(z_obs_pred["visual"], z_obs_tgt["visual"]).mean(
            dim=tuple(range(2, z_obs_pred["visual"].ndim))
        )
        loss_proprio = _proprio_or_zero(
            loss_visual,
            z_obs_pred,
            z_obs_tgt,
            lambda pred, tgt: _metric(pred, tgt).mean(dim=tuple(range(2, pred.ndim))),
        )
        loss_visual = (loss_visual * coeffs).mean(dim=1)
        loss_proprio = (loss_proprio * coeffs).mean(dim=1)
        return loss_visual + alpha * loss_proprio

    return objective_fn_all


def objective_staged(alpha: float, base: float) -> ObjectiveFn:
    """Terminal-match objective for early MPC iterations, full-horizon afterwards."""
    fn_last = objective_last(alpha, base)
    fn_all = objective_all(alpha, base)

    def objective_fn_staged(z_obs_pred, z_obs_tgt, step=None):
        if step is None:
            return fn_all(z_obs_pred=z_obs_pred, z_obs_tgt=z_obs_tgt)
        # stage 1: optimize only terminal match
        if step < z_obs_pred["visual"].shape[1] - 1:
            return fn_last(z_obs_pred=z_obs_pred, z_obs_tgt=z_obs_tgt)
        # stage 2: use the full-horizon weighted objective
        return fn_all(z_obs_pred=z_obs_pred, z_obs_tgt=z_obs_tgt, coeffs=None)

    return objective_fn_staged


OBJECTIVES: dict[str, Callable[[float, float], ObjectiveFn]] = {
    "last": objective_last,
    "all": objective_all,
    "staged": objective_staged,
}


def create_objective_fn(alpha: float, base: float, mode: str = "last") -> ObjectiveFn:
    """Build an objective function.

    Args:
        alpha: weight of the proprio term relative to the visual term.
        base: per-frame weight base; only used by the "all"/"staged" modes.
        mode: one of ``OBJECTIVES``.
    """
    if mode not in OBJECTIVES:
        raise ValueError(f"Unknown objective mode '{mode}'. Choose from: {list(OBJECTIVES)}")
    return OBJECTIVES[mode](alpha, base)

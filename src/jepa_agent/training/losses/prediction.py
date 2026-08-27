"""The 1-step latent prediction loss, sliced per modality.

Shared by the trainer (``JEPAWorldModel.forward``) and test-time adaptation so both
optimize the identical objective.
"""

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from jepa_agent.models.conditioning import ActionConditioner


class PredictionLosses(NamedTuple):
    total: torch.Tensor
    """MSE over everything except action dims (visual + proprio) — the training term."""

    visual: torch.Tensor
    """MSE over visual dims only (logged)."""

    proprio: torch.Tensor
    """MSE over proprio dims only (logged; zero when proprio is absent)."""


def prediction_loss(
    z_pred: torch.Tensor,
    z_tgt: torch.Tensor,
    conditioner: "ActionConditioner",
) -> PredictionLosses:
    """Latent MSE between predictions and targets, excluding action dims.

    ``z_tgt`` arrives already detached (or not) per the model's target strategy.
    """
    visual = F.mse_loss(conditioner.visual(z_pred), conditioner.visual(z_tgt))
    pred_proprio = conditioner.proprio(z_pred)
    tgt_proprio = conditioner.proprio(z_tgt)
    if pred_proprio is not None and tgt_proprio is not None:
        proprio = F.mse_loss(pred_proprio, tgt_proprio)
    else:
        proprio = z_pred.new_zeros(())
    total = F.mse_loss(conditioner.visual_proprio(z_pred), conditioner.visual_proprio(z_tgt))
    return PredictionLosses(total=total, visual=visual, proprio=proprio)

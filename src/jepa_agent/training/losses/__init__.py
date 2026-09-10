"""Training objective: a weighted sum of loss terms (docs/design/world-model.md)."""

from jepa_agent.training.losses.objective import (
    LatentSource,
    Loss,
    LossContext,
    Objective,
    TargetMode,
)
from jepa_agent.training.losses.terms import (
    Covar,
    Curv,
    PredMSE,
    ReconMSE,
    Var,
    cos_curvature,
    prediction_mse,
)

__all__ = [
    "Covar",
    "Curv",
    "LatentSource",
    "Loss",
    "LossContext",
    "Objective",
    "PredMSE",
    "ReconMSE",
    "TargetMode",
    "Var",
    "cos_curvature",
    "prediction_mse",
]

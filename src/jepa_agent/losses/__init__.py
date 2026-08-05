"""Training objectives: prediction loss, target strategies, and regularizers."""

from jepa_agent.losses.prediction import PredictionLosses, prediction_loss
from jepa_agent.losses.regularizers import (
    Curvature,
    LossContext,
    Regularizer,
    RegularizerOutput,
    VICReg,
)
from jepa_agent.losses.targets import OnlineTarget, StopGradTarget, TargetStrategy

__all__ = [
    "Curvature",
    "LossContext",
    "OnlineTarget",
    "PredictionLosses",
    "Regularizer",
    "RegularizerOutput",
    "StopGradTarget",
    "TargetStrategy",
    "VICReg",
    "prediction_loss",
]

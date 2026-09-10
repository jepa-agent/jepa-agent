"""Training objectives: a weighted sum of loss terms (docs/design/world-model.md).

:class:`Objective` runs every configured :class:`Loss` term on the
:class:`LossContext` the world model's ``forward`` fills and sums
``weight * value``. Terms live one family per module, like the heads.
"""

from jepa_agent.models.objectives.base import (
    LatentSource,
    Loss,
    LossContext,
    Objective,
    TargetMode,
)
from jepa_agent.models.objectives.curvature import Curv, cos_curvature
from jepa_agent.models.objectives.prediction import PredMSE, prediction_mse
from jepa_agent.models.objectives.reconstruction import ReconMSE
from jepa_agent.models.objectives.vicreg import Covar, Var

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

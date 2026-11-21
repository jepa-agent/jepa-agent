"""Training objectives: a weighted sum of loss terms (docs/design/objectives.md).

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
from jepa_agent.models.objectives.inverse_dynamics import InverseDynamicsMSE
from jepa_agent.models.objectives.prediction import PredMSE, prediction_mse
from jepa_agent.models.objectives.reconstruction import ReconMSE
from jepa_agent.models.objectives.sigreg import SigReg, SigRegConfig, sigreg_epps_pulley
from jepa_agent.models.objectives.vicreg import (
    Covar,
    Var,
    VarianceFloor,
    VarianceFloorConfig,
    variance_floor,
)

__all__ = [
    "Covar",
    "Curv",
    "InverseDynamicsMSE",
    "LatentSource",
    "Loss",
    "LossContext",
    "Objective",
    "PredMSE",
    "ReconMSE",
    "SigReg",
    "SigRegConfig",
    "TargetMode",
    "Var",
    "VarianceFloor",
    "VarianceFloorConfig",
    "cos_curvature",
    "prediction_mse",
    "sigreg_epps_pulley",
    "variance_floor",
]

"""World-model components: contracts, encoders, predictors, heads, and composition."""

from jepa_agent.models.base import (
    Decoder,
    Encoder,
    Fusion,
    Head,
    Modality,
    Predictor,
    WorldModel,
)
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.encoders import ProprioceptiveEmbedding, VisualProprioEncoder
from jepa_agent.models.heads import (
    AvgPoolHead,
    FlattenPoolHead,
    InverseDynamicsHead,
    MLPPoolHead,
    TransposedConvDecoder,
    VQVAEDecoder,
)
from jepa_agent.models.jepa_wm import JEPAWorldModel, JEPAWorldModelOutput

__all__ = [
    "AvgPoolHead",
    "Decoder",
    "Encoder",
    "FlattenPoolHead",
    "Fusion",
    "Head",
    "InverseDynamicsHead",
    "JEPAWorldModel",
    "JEPAWorldModelOutput",
    "MLPPoolHead",
    "Modality",
    "Predictor",
    "ProprioceptiveEmbedding",
    "TransposedConvDecoder",
    "VQVAEDecoder",
    "VisualProprioEncoder",
    "WorldModel",
    "build_jepa_wm",
]

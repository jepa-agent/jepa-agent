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
from jepa_agent.models.encoders import ConcatEncoder, GridPool, ProprioceptiveEmbedding
from jepa_agent.models.heads import (
    AvgPoolHead,
    FlattenPoolHead,
    InverseDynamicsHead,
    MLPPoolHead,
    TransposedConvDecoder,
    ViewsDecoder,
    VQVAEDecoder,
)
from jepa_agent.models.jepa_wm import JEPAWorldModel, JEPAWorldModelOutput

__all__ = [
    "AvgPoolHead",
    "ConcatEncoder",
    "Decoder",
    "Encoder",
    "FlattenPoolHead",
    "Fusion",
    "GridPool",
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
    "ViewsDecoder",
    "WorldModel",
    "build_jepa_wm",
]

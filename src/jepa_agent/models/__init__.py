"""World-model components: contracts, encoders, predictors, heads, and composition."""

from jepa_agent.models.base import Decoder, Encoder, Fusion, Head, Modality, Predictor
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.encoders import (
    DummyRepeatActionEncoder,
    ProprioceptiveEmbedding,
    VisualProprioEncoder,
)
from jepa_agent.models.heads import (
    AvgPoolHead,
    FlattenPoolHead,
    MLPPoolHead,
    TransposedConvDecoder,
    VQVAEDecoder,
)
from jepa_agent.models.jepa_wm import JEPAWorldModel, JEPAWorldModelOutput

__all__ = [
    "AvgPoolHead",
    "Decoder",
    "DummyRepeatActionEncoder",
    "Encoder",
    "FlattenPoolHead",
    "Fusion",
    "Head",
    "JEPAWorldModel",
    "JEPAWorldModelOutput",
    "MLPPoolHead",
    "Modality",
    "Predictor",
    "ProprioceptiveEmbedding",
    "TransposedConvDecoder",
    "VQVAEDecoder",
    "VisualProprioEncoder",
    "build_jepa_wm",
]

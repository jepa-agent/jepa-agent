"""Encoders: visual backbones, vector (action/proprio) encoders, and the fused
observation encoder — all under the :class:`~jepa_agent.models.base.Encoder`
contract, ``(b, t, ...) -> (b, t, num_tokens, emb_dim)``."""

from jepa_agent.models.encoders.concat import ConcatEncoder
from jepa_agent.models.encoders.dino import DinoV2Encoder
from jepa_agent.models.encoders.dino_projected import ProjectedDinoV2Encoder
from jepa_agent.models.encoders.pool import GridPool
from jepa_agent.models.encoders.projectors import ChannelProjector, GlobalProjector
from jepa_agent.models.encoders.resnet import (
    ResNet18Encoder,
    ResNetSpatial,
    SmallResNet,
    SmallResNetGeM,
)
from jepa_agent.models.encoders.vector import (
    ActionEmbedder,
    IdentityEmbedding,
    ProprioceptiveEmbedding,
)
from jepa_agent.models.encoders.visual_proprio import VisualProprioEncoder
from jepa_agent.models.encoders.vit import ViTEncoder

__all__ = [
    "ActionEmbedder",
    "ChannelProjector",
    "ConcatEncoder",
    "DinoV2Encoder",
    "GlobalProjector",
    "GridPool",
    "IdentityEmbedding",
    "ProjectedDinoV2Encoder",
    "ProprioceptiveEmbedding",
    "ResNet18Encoder",
    "ResNetSpatial",
    "SmallResNet",
    "SmallResNetGeM",
    "ViTEncoder",
    "VisualProprioEncoder",
]

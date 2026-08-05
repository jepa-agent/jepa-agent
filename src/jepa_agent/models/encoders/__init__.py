"""Visual encoders satisfying the :class:`~jepa_agent.models.encoders.base.Encoder` contract."""

from jepa_agent.models.encoders.base import Encoder, last_child_parameters
from jepa_agent.models.encoders.dino import DinoV2Encoder
from jepa_agent.models.encoders.dummy import DummyEncoder
from jepa_agent.models.encoders.projectors import ChannelProjector, GlobalProjector
from jepa_agent.models.encoders.resnet import (
    ResNet18Encoder,
    ResNetSpatial,
    SmallResNet,
    SmallResNetGeM,
)

__all__ = [
    "ChannelProjector",
    "DinoV2Encoder",
    "DummyEncoder",
    "Encoder",
    "GlobalProjector",
    "ResNet18Encoder",
    "ResNetSpatial",
    "SmallResNet",
    "SmallResNetGeM",
    "last_child_parameters",
]

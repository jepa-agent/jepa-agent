"""Encoders per input modality: visual backbones satisfying the
:class:`~jepa_agent.models.encoders.base.Encoder` contract, and vector
encoders for actions and proprioception."""

from jepa_agent.models.encoders.base import Encoder
from jepa_agent.models.encoders.dino import DinoV2Encoder
from jepa_agent.models.encoders.dummy import DummyEncoder
from jepa_agent.models.encoders.projectors import ChannelProjector, GlobalProjector
from jepa_agent.models.encoders.resnet import (
    ResNet18Encoder,
    ResNetSpatial,
    SmallResNet,
    SmallResNetGeM,
)
from jepa_agent.models.encoders.vector import DummyRepeatActionEncoder, ProprioceptiveEmbedding

__all__ = [
    "ChannelProjector",
    "DinoV2Encoder",
    "DummyEncoder",
    "DummyRepeatActionEncoder",
    "Encoder",
    "GlobalProjector",
    "ProprioceptiveEmbedding",
    "ResNet18Encoder",
    "ResNetSpatial",
    "SmallResNet",
    "SmallResNetGeM",
]

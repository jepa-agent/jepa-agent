"""Readouts over the latent: pixel decoders and pooled global features.

Every head satisfies :class:`~jepa_agent.models.base.Head` — it receives the
encoder's ``split(z)`` dict and returns one tensor — and is composed into the
world model by name through the ``model/head`` config group.
"""

from jepa_agent.models.heads.inverse_dynamics import InverseDynamicsHead
from jepa_agent.models.heads.pooling import AvgPoolHead, FlattenPoolHead, MLPPoolHead
from jepa_agent.models.heads.transposed_conv import TransposedConvDecoder
from jepa_agent.models.heads.views import ViewsDecoder
from jepa_agent.models.heads.vqvae import VQVAEDecoder

__all__ = [
    "AvgPoolHead",
    "FlattenPoolHead",
    "InverseDynamicsHead",
    "MLPPoolHead",
    "TransposedConvDecoder",
    "VQVAEDecoder",
    "ViewsDecoder",
]

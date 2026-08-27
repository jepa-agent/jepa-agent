"""Decoders mapping latents back to pixels. Contract: ``forward(z) -> (recon, diff)``."""

from jepa_agent.models.decoders.transposed_conv import TransposedConvDecoder
from jepa_agent.models.decoders.vqvae import VQVAE

__all__ = ["VQVAE", "TransposedConvDecoder"]

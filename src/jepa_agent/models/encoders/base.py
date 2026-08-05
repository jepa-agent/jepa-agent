"""The encoder contract consumed by the world model and test-time adaptation."""

from typing import Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class Encoder(Protocol):
    """Structural contract for visual encoders.

    Attributes:
        emb_dim: feature width of the returned tokens.
        latent_ndim: 1 for a single global token, 2 for a patch grid.
        patch_size: token grid stride for ViT-style backbones. When set, the
            world model resizes inputs so the token grid matches the decoder's
            stride-16 grid; ``None`` means inputs pass through unchanged.
    """

    emb_dim: int
    latent_ndim: int
    patch_size: int | None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, P, emb_dim)."""
        ...

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        """Parameters test-time adaptation may update (never a frozen backbone)."""
        ...


def last_child_parameters(module: nn.Module, last_layer_only: bool = True) -> list[nn.Parameter]:
    """Default ``tta_parameters`` for encoders without a frozen backbone:
    the last registered submodule (typically the projection head), or everything."""
    if last_layer_only:
        children = list(module.named_children())
        if children:
            return list(children[-1][1].parameters())
    return list(module.parameters())

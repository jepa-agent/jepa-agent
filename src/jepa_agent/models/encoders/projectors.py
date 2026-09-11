"""Projection heads applied on top of a frozen patch-token backbone.

Both report ``out_dim`` and the token grid they emit so the encoder that owns
them can state ``emb_dim``/``num_tokens`` at construction.
"""

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _as_namespace(cfg: Any) -> Any:
    """Allow conv-layer specs as plain dicts, DictConfigs, or attribute objects."""
    if isinstance(cfg, Mapping):
        return SimpleNamespace(**cfg)
    return cfg


def _conv_out_size(size: int, cfg: Any) -> int:
    return (size + 2 * cfg.padding - cfg.kernel_size) // cfg.stride + 1


class GlobalProjector(nn.Module):
    """Conv downsampling + adaptive pooling into a global (or tiny-grid) code."""

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 384,
        hidden: int = 384,
        pool_hw: int = 1,
        gn_groups: int = 8,
        conv_layers: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.pool_hw = int(pool_hw)
        self.out_dim = out_dim

        self.mix = nn.Conv2d(in_dim, hidden, kernel_size=1, bias=False)
        self.gn0 = nn.GroupNorm(num_groups=max(1, min(gn_groups, hidden)), num_channels=hidden)

        blocks: list[nn.Module] = []
        layer_cfgs = [_as_namespace(c) for c in (conv_layers or [])]
        for cfg in layer_cfgs:
            blocks.append(
                nn.Conv2d(
                    cfg.in_dim,
                    cfg.out_dim,
                    kernel_size=cfg.kernel_size,
                    stride=cfg.stride,
                    padding=cfg.padding,
                    bias=False,
                )
            )
            blocks.append(
                nn.GroupNorm(
                    num_groups=max(1, min(gn_groups, cfg.out_dim)),
                    num_channels=cfg.out_dim,
                )
            )
            blocks.append(nn.GELU())
        last_dim = layer_cfgs[-1].out_dim
        self.down_blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((self.pool_hw, self.pool_hw))
        self.head = nn.Conv2d(last_dim, out_dim, kernel_size=1, bias=False)
        self.ln = nn.LayerNorm(out_dim)

    def grid_size(self, size: int) -> int:
        """Side length of the token grid emitted for a ``size``-wide input grid."""
        return self.pool_hw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) -> (B, pool_hw**2, out_dim)."""
        x = F.gelu(self.gn0(self.mix(x)))
        x = self.down_blocks(x)
        x = self.pool(x)  # [B, C, pool_hw, pool_hw]
        x = self.head(x)
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, pool_hw^2, out_dim]
        return self.ln(x)


class ChannelProjector(nn.Module):
    """Conv stack over the token grid that keeps spatial layout, changing channels.

    ``norm_type`` selects the per-layer normalization (``batch``, ``layer``, or
    none). Only the selected stack is built: a parameter no forward touches
    never receives a gradient, and DDP refuses to train such a module.
    """

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 384,
        norm_type: str | None = None,
        conv_layers: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if norm_type not in (None, "batch", "layer"):
            raise ValueError(f"Unknown norm_type {norm_type!r}; use batch, layer, or null")
        self.norm_type = norm_type
        self.out_dim = out_dim
        self._layer_cfgs = [_as_namespace(c) for c in (conv_layers or [])]
        self.conv_layers = nn.ModuleList()
        for cfg in self._layer_cfgs:
            self.conv_layers.append(
                nn.Conv2d(
                    in_channels=cfg.in_dim,
                    out_channels=cfg.out_dim,
                    kernel_size=cfg.kernel_size,
                    stride=cfg.stride,
                    padding=cfg.padding,
                )
            )
        # the attribute names are the checkpoint prefixes; only one stack exists
        if norm_type == "batch":
            self.batch_norm_layers = nn.ModuleList(
                nn.BatchNorm2d(cfg.out_dim) for cfg in self._layer_cfgs
            )
        elif norm_type == "layer":
            self.layer_norm_layers = nn.ModuleList(
                nn.LayerNorm(cfg.out_dim) for cfg in self._layer_cfgs
            )

        self.activation = nn.ReLU()

    def grid_size(self, size: int) -> int:
        """Side length of the token grid emitted for a ``size``-wide input grid."""
        for cfg in self._layer_cfgs:
            size = _conv_out_size(size, cfg)
        return size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) -> (B, h' * w', out_dim)."""
        for i, conv in enumerate(self.conv_layers):
            x = conv(x)
            if self.norm_type == "batch":
                x = self.batch_norm_layers[i](x)
            elif self.norm_type == "layer":
                x = x.permute(0, 2, 3, 1)
                x = self.layer_norm_layers[i](x)
                x = x.permute(0, 3, 1, 2)
            if len(self.conv_layers) > 1 and i != len(self.conv_layers) - 1:
                x = self.activation(x)

        return x.flatten(2).transpose(1, 2)  # [B, HW, out_dim]

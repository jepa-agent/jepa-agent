"""Projection heads applied on top of a frozen patch-token backbone."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.gn0(self.mix(x)))  # [B, C, 14, 14]
        x = self.down_blocks(x)
        x = self.pool(x)  # [B, C, pool_hw, pool_hw]
        x = self.head(x)
        if self.pool_hw == 1:
            x = x.flatten(1)  # [B, out_dim]
            return self.ln(x)
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, pool_hw^2, out_dim]
        return self.ln(x)


class ChannelProjector(nn.Module):
    """Conv stack over the token grid that keeps spatial layout, changing channels."""

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 384,
        norm_type: str | None = None,
        conv_layers: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.norm_type = norm_type
        self.conv_layers = nn.ModuleList()
        self.batch_norm_layers = nn.ModuleList()
        self.layer_norm_layers = nn.ModuleList()

        for cfg in (_as_namespace(c) for c in (conv_layers or [])):
            out_ch = cfg.out_dim
            self.conv_layers.append(
                nn.Conv2d(
                    in_channels=cfg.in_dim,
                    out_channels=cfg.out_dim,
                    kernel_size=cfg.kernel_size,
                    stride=cfg.stride,
                    padding=cfg.padding,
                )
            )
            self.batch_norm_layers.append(nn.BatchNorm2d(out_ch))
            self.layer_norm_layers.append(nn.LayerNorm(out_ch))

        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

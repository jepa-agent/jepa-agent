"""The DINO-WM conv decoder over a square token grid (the "VQVAE decoder").

The codebook of the original VQ-VAE is gone: every configuration in this repo
ran with quantization off, and on detached latents the commitment term never
produced a gradient anyway.
"""

import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from jepa_agent.models.base import Decoder, Modality


class ResBlock(nn.Module):
    def __init__(self, in_channel: int, channel: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, in_channel, 1),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.conv(input) + input


class ConvUpsampler(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        channel: int,
        n_res_block: int,
        n_res_channel: int,
        stride: int,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = [nn.Conv2d(in_channel, channel, 3, padding=1)]
        for _ in range(n_res_block):
            blocks.append(ResBlock(channel, n_res_channel))
        blocks.append(nn.ReLU(inplace=True))

        if stride == 4:
            blocks.extend(
                [
                    nn.ConvTranspose2d(channel, channel // 2, 4, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                    nn.ConvTranspose2d(channel // 2, out_channel, 4, stride=2, padding=1),
                ]
            )
        elif stride == 2:
            blocks.append(nn.ConvTranspose2d(channel, out_channel, 4, stride=2, padding=1))

        self.blocks = nn.Sequential(*blocks)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.blocks(input)


class ProjectorDecoder(nn.Module):
    """Inverts a ChannelProjector-style conv stack with transposed convolutions."""

    def __init__(self, projector_cfg: Any) -> None:
        super().__init__()
        conv_layers = [self._as_ns(c) for c in reversed(list(projector_cfg.conv_layers))]
        self.deconv_layers = nn.ModuleList()
        for cfg in conv_layers:
            self.deconv_layers.append(
                nn.ConvTranspose2d(
                    in_channels=cfg.out_dim,
                    out_channels=cfg.in_dim,
                    kernel_size=cfg.kernel_size,
                    stride=cfg.stride,
                    padding=cfg.padding,
                    output_padding=getattr(cfg, "output_padding", 0),
                )
            )
        self.activation = nn.ReLU(inplace=True)

    @staticmethod
    def _as_ns(cfg: Any) -> Any:
        return SimpleNamespace(**cfg) if isinstance(cfg, Mapping) else cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, deconv in enumerate(self.deconv_layers):
            x = deconv(x)
            if i != len(self.deconv_layers) - 1:
                x = self.activation(x)
        return x


class VQVAEDecoder(Decoder):
    """Conv decoder from a square grid of visual tokens to pixels.

    ``projector_cfg`` (a ChannelProjector spec) inserts a transposed-conv
    inverse of the encoder's projector first, so the decoder sees the
    backbone width.
    """

    def __init__(
        self,
        in_channel: int = 3,
        channel: int = 128,
        n_res_block: int = 2,
        n_res_channel: int = 32,
        emb_dim: int = 64,
        projector_cfg: Any = None,
        trainable: bool = True,
    ) -> None:
        super().__init__(trainable=trainable)
        self.projector_cfg = projector_cfg
        self.proj_decoder: ProjectorDecoder | None = None

        decoder_emb_dim = emb_dim
        if projector_cfg is not None:
            first = ProjectorDecoder._as_ns(next(iter(projector_cfg.conv_layers)))
            decoder_emb_dim = first.in_dim
            self.proj_decoder = ProjectorDecoder(projector_cfg=projector_cfg)

        self.upsample_b = ConvUpsampler(
            decoder_emb_dim, decoder_emb_dim, channel, n_res_block, n_res_channel, stride=4
        )
        self.dec = ConvUpsampler(
            decoder_emb_dim, in_channel, channel, n_res_block, n_res_channel, stride=4
        )

    def check_tokens(self, num_tokens: int) -> None:
        side = math.isqrt(num_tokens)
        if side * side != num_tokens:
            raise ValueError(f"VQVAEDecoder needs a square token grid, got {num_tokens} tokens")

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        """visual (b, t, h*w, emb_dim) -> (b, t, 3, H, W)."""
        tokens = z[Modality.VISUAL]
        b, t, num_patches = tokens.shape[:3]
        self.check_tokens(num_patches)
        side = math.isqrt(num_patches)
        x = rearrange(tokens, "b t (h w) e -> (b t) e h w", h=side, w=side)
        if self.proj_decoder is not None:
            x = self.proj_decoder(x)
        if x.shape[-2:] != (14, 14):
            x = F.interpolate(x, size=(14, 14), mode="bilinear", align_corners=False)
        x = self.dec(self.upsample_b(x))
        return x.unflatten(0, (b, t))

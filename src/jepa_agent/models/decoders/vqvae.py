# The Quantize module is ported from https://github.com/deepmind/sonnet
# (Copyright 2018 The Sonnet Authors, Apache License 2.0) via its popular
# PyTorch port; the license notice is preserved as required.
"""VQ-VAE style decoder; with ``quantize=False`` it is a plain conv decoder."""

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def _all_reduce(tensor: torch.Tensor) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor)


class Quantize(nn.Module):
    embed: torch.Tensor
    cluster_size: torch.Tensor
    embed_avg: torch.Tensor

    def __init__(self, dim: int, n_embed: int, decay: float = 0.99, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.n_embed = n_embed
        self.decay = decay
        self.eps = eps

        embed = torch.randn(dim, n_embed)
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.zeros(n_embed))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flatten = input.reshape(-1, self.dim)
        dist_sq = (
            flatten.pow(2).sum(1, keepdim=True)
            - 2 * flatten @ self.embed
            + self.embed.pow(2).sum(0, keepdim=True)
        )
        _, embed_ind = (-dist_sq).max(1)
        embed_onehot = F.one_hot(embed_ind, self.n_embed).type(flatten.dtype)
        embed_ind = embed_ind.view(*input.shape[:-1])
        quantize = self.embed_code(embed_ind)

        if self.training:
            embed_onehot_sum = embed_onehot.sum(0)
            embed_sum = flatten.transpose(0, 1) @ embed_onehot

            _all_reduce(embed_onehot_sum)
            _all_reduce(embed_sum)

            self.cluster_size.data.mul_(self.decay).add_(embed_onehot_sum, alpha=1 - self.decay)
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
            n = self.cluster_size.sum()
            cluster_size = (self.cluster_size + self.eps) / (n + self.n_embed * self.eps) * n
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(0)
            self.embed.data.copy_(embed_normalized)

        diff = (quantize.detach() - input).pow(2).mean()
        quantize = input + (quantize - input).detach()

        return quantize, diff, embed_ind

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.embed.transpose(0, 1))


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


class Decoder(nn.Module):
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


class VQVAE(nn.Module):
    def __init__(
        self,
        in_channel: int = 3,
        channel: int = 128,
        n_res_block: int = 2,
        n_res_channel: int = 32,
        emb_dim: int = 64,
        n_embed: int = 512,
        decay: float = 0.99,
        quantize: bool = True,
        projector_cfg: Any = None,
    ) -> None:
        super().__init__()
        self.quantize = quantize
        self.quantize_b = Quantize(emb_dim, n_embed, decay=decay)
        self.projector_cfg = projector_cfg
        self.proj_decoder: ProjectorDecoder | None = None

        if not quantize:
            for param in self.quantize_b.parameters():
                param.requires_grad = False

        decoder_emb_dim = emb_dim
        if projector_cfg is not None:
            first = ProjectorDecoder._as_ns(next(iter(projector_cfg.conv_layers)))
            decoder_emb_dim = first.in_dim
            self.proj_decoder = ProjectorDecoder(projector_cfg=projector_cfg)

        self.upsample_b = Decoder(
            decoder_emb_dim, decoder_emb_dim, channel, n_res_block, n_res_channel, stride=4
        )
        self.dec = Decoder(
            decoder_emb_dim, in_channel, channel, n_res_block, n_res_channel, stride=4
        )

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """input: (b, t, num_patches, emb_dim) -> ((b*t, 3, H, W), vq diff)."""
        num_patches = input.shape[2]
        num_side_patches = int(num_patches**0.5)
        input = rearrange(
            input, "b t (h w) e -> (b t) h w e", h=num_side_patches, w=num_side_patches
        )

        if self.quantize:
            quant_b, diff_b, _ = self.quantize_b(input)
        else:
            quant_b, diff_b = input, torch.zeros(1, device=input.device)

        quant_b = quant_b.permute(0, 3, 1, 2)
        diff_b = diff_b.unsqueeze(0)
        dec = self.decode(quant_b)
        return dec, diff_b  # diff is 0 if no quantization

    def decode(self, quant_b: torch.Tensor) -> torch.Tensor:
        if self.proj_decoder is not None:
            quant_b = self.proj_decoder(quant_b)
        if quant_b.shape[-2:] != (14, 14):
            quant_b = F.interpolate(quant_b, size=(14, 14), mode="bilinear", align_corners=False)
        upsample_b = self.upsample_b(quant_b)
        return self.dec(upsample_b)

    def decode_code(self, code_b: torch.Tensor) -> torch.Tensor:
        quant_b = self.quantize_b.embed_code(code_b)
        quant_b = quant_b.permute(0, 3, 1, 2)
        return self.decode(quant_b)

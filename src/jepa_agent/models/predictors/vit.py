# Adapted from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py (MIT).
"""Causal ViT predictor over flattened (time x patch) token sequences."""

from typing import cast

import torch
from einops import rearrange
from torch import nn


def generate_mask_matrix(npatch: int, nwindow: int) -> torch.Tensor:
    """Block-causal mask: frame i attends to all patches of frames 0..i."""
    zeros = torch.zeros(npatch, npatch)
    ones = torch.ones(npatch, npatch)
    rows = []
    for i in range(nwindow):
        row = torch.cat([ones] * (i + 1) + [zeros] * (nwindow - i - 1), dim=1)
        rows.append(row)
    return torch.cat(rows, dim=0).unsqueeze(0).unsqueeze(0)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    causal_mask: torch.Tensor

    def __init__(
        self,
        dim: int,
        num_patches: int,
        num_frames: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )
        # Non-persistent: the mask is derived from constructor args, never checkpointed,
        # and moves with the module across devices.
        self.register_buffer(
            "causal_mask", generate_mask_matrix(num_patches, num_frames), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.size()
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        dots = dots.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_patches: int,
        num_frames: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            dim,
                            num_patches=num_patches,
                            num_frames=num_frames,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                        ),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for pair in self.layers:
            blocks = cast(nn.ModuleList, pair)
            x = blocks[0](x) + x  # attention
            x = blocks[1](x) + x  # feed-forward
        return self.norm(x)


class ViTPredictor(nn.Module):
    def __init__(
        self,
        *,
        num_patches: int,
        num_frames: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            dim,
            num_patches=num_patches,
            num_frames=num_frames,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        """Parameters test-time adaptation may update: the last transformer block
        plus the final norm, or everything."""
        if not last_layer_only:
            return list(self.parameters())
        return [
            *self.transformer.layers[-1].parameters(),
            *self.transformer.norm.parameters(),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, num_frames * num_patches, dim), causally predicted in place."""
        _, n, _ = x.shape
        x = x + self.pos_embedding[:, :n]
        x = self.dropout(x)
        return self.transformer(x)

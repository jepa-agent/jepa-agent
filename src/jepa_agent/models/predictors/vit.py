# Adapted from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py (MIT).
"""Causal ViT predictor over flattened (time x token) sequences.

The predictor owns the action conditioning: action embeddings are fused into
the observation tokens per :class:`~jepa_agent.models.base.Fusion` before the
transformer, and only the observation part of every output token comes back.
"""

from typing import cast

import torch
from einops import rearrange, repeat
from torch import nn

from jepa_agent.models.base import Fusion, Predictor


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


class ViTPredictor(Predictor):
    """Block-causal transformer over ``num_hist`` frames of conditioned tokens.

    Args:
        num_hist / num_pred: the training window (history frames conditioned
            on, frames predicted past them).
        num_tokens: observation tokens per frame the encoder emits.
        dim: width of those tokens.
        action_emb_dim: width of the action embedding fused into each frame.
        fusion: ``BROADCAST`` widens every token by
            ``action_emb_dim * num_action_repeat``; ``TOKEN`` appends the action
            as one extra token (and requires ``action_emb_dim == dim``).
    """

    def __init__(
        self,
        *,
        num_hist: int,
        num_pred: int,
        num_tokens: int,
        dim: int,
        action_emb_dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        fusion: Fusion | str = Fusion.BROADCAST,
        num_action_repeat: int = 1,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.num_tokens = num_tokens
        self.dim = dim
        self.action_emb_dim = action_emb_dim
        self.fusion = Fusion(fusion)
        self.num_action_repeat = num_action_repeat

        match self.fusion:
            case Fusion.BROADCAST:
                self.action_dim = action_emb_dim * num_action_repeat
                model_dim = dim + self.action_dim
                seq_tokens = num_tokens
            case Fusion.TOKEN:
                if action_emb_dim != dim:
                    raise ValueError(
                        f"TOKEN fusion needs action_emb_dim == dim, got {action_emb_dim} != {dim}"
                    )
                self.action_dim = action_emb_dim
                model_dim = dim
                seq_tokens = num_tokens + 1
            case _:
                raise ValueError(f"Unknown {fusion=}")
        self.model_dim = model_dim
        self.seq_tokens = seq_tokens
        """Tokens per frame inside the transformer (observation + action)."""

        self.pos_embedding = nn.Parameter(torch.randn(1, num_hist * seq_tokens, model_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            model_dim,
            num_patches=seq_tokens,
            num_frames=num_hist,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

    def fuse(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """(b, t, p, d) + (b, t, 1, d_a) -> (b, t, seq_tokens, model_dim)."""
        if self.fusion is Fusion.TOKEN:
            return torch.cat([z, a], dim=2)
        a = repeat(a, "b t 1 d -> b t p d", p=z.shape[2])
        a = a.repeat(1, 1, 1, self.num_action_repeat)
        return torch.cat([z, a], dim=3)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if z.shape[2] != self.num_tokens:
            raise ValueError(
                f"Predictor was sized for {self.num_tokens} tokens/frame but received "
                f"{z.shape[2]}: the encoder's build-time num_tokens disagrees with its "
                "runtime output, so the causal mask and positional embeddings would "
                "silently degenerate."
            )
        if a.shape[2] != 1 or a.shape[3] != self.action_emb_dim:
            raise ValueError(
                f"Expected action embeddings (b, t, 1, {self.action_emb_dim}), got {tuple(a.shape)}"
            )
        t = z.shape[1]
        x = rearrange(self.fuse(z, a), "b t p d -> b (t p) d")
        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.dropout(x)
        x = self.transformer(x)
        x = rearrange(x, "b (t p) d -> b t p d", t=t)
        return x[:, :, : self.num_tokens, : self.dim]

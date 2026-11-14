# Adapted from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py (MIT).
"""Causal ViT predictor over flattened (time x token) sequences.

The predictor owns the action conditioning: action embeddings are fused into
the observation tokens per :class:`~jepa_agent.models.base.Fusion` before the
transformer, and only the observation part of every output token comes back.

The block-causal mask is geometry of the input and is derived from the fused
tensor's own layout at every forward, so it can never disagree with it. Only
the learned positional embedding is sized at construction, and ``forward``
checks the input tiles it exactly.
"""

import math
from typing import cast

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn

from jepa_agent.models.base import Fusion, Predictor


def block_causal_mask(
    num_tokens: int, num_frames: int, device: torch.device | None = None
) -> torch.Tensor:
    """``(num_frames * num_tokens,)**2`` bool mask: a query in frame i may attend
    to every token of frames 0..i (True = attend)."""
    frame = torch.arange(num_frames, device=device).repeat_interleave(num_tokens)
    return frame[:, None] >= frame[None, :]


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
    def __init__(
        self,
        dim: int,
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
        # Attention dropout is applied inside the fused kernel, so it is a
        # probability here rather than an nn.Dropout module. The output
        # projection below keeps its own nn.Dropout.
        self.attn_dropout_p = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (b, n, dim); mask: (n, n) bool, True where a query may attend."""
        if mask.dtype is not torch.bool:
            raise TypeError(
                "attention mask must be bool (True = may attend); a float mask is ADDED "
                f"to the scores rather than filtering them, so {mask.dtype} would attend "
                "everywhere while still running"
            )
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)

        # One fused kernel in place of matmul -> mask -> softmax -> dropout ->
        # matmul. The mask is bool, so it filters rather than being added. scale
        # is stated rather than defaulted. Attention dropout now runs inside the
        # kernel, on a different RNG stream than the nn.Dropout it replaces.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            scale=self.scale,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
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
                        Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
            )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, *, return_pre_norm: bool = False
    ) -> torch.Tensor:
        for pair in self.layers:
            blocks = cast(nn.ModuleList, pair)
            x = blocks[0](x, mask) + x  # attention
            x = blocks[1](x) + x  # feed-forward
        return x if return_pre_norm else self.norm(x)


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
        skip: ``None`` (default) for the transformer output, or ``"identity"``
            for an identity copy plus a gated pre-normalization residual.
        skip_fixed: freeze the identity copy when true; defaults to false
            and requires ``skip="identity"``.
        skip_gate_init: initial value of each learned channel gate, default 0.
            A nonzero value requires ``skip="identity"``.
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
        skip: str | None = None,
        skip_fixed: bool = False,
        skip_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        if skip not in (None, "identity"):
            raise ValueError("skip must be None or identity")
        if not isinstance(skip_fixed, bool) or (skip_fixed and skip != "identity"):
            raise ValueError("skip_fixed needs skip=identity")
        if isinstance(skip_gate_init, bool) or not math.isfinite(skip_gate_init):
            raise ValueError("skip_gate_init must be finite")
        if skip_gate_init != 0 and skip is None:
            raise ValueError("skip_gate_init needs skip")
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
        self.seq_tokens = seq_tokens  # tokens per frame inside the transformer (obs + action)

        self.pos_embedding = nn.Parameter(torch.randn(1, num_hist * seq_tokens, model_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            model_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

        self.skip = None
        if skip is not None:
            self.skip = nn.Linear(dim, dim, bias=False, device="meta")
            self.skip.weight = nn.Parameter(torch.eye(dim))
            self.transformer.norm.requires_grad_(False)
            self.skip.weight.requires_grad_(not skip_fixed)
            self.skip_gate = nn.Parameter(torch.full((dim,), float(skip_gate_init)))

    def fuse(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """(b, t, p, d) + (b, t, 1, d_a) -> (b, t, seq_tokens, model_dim)."""
        if self.fusion is Fusion.TOKEN:
            return torch.cat([z, a], dim=2)
        a = repeat(a, "b t 1 d -> b t p d", p=z.shape[2])
        a = a.repeat(1, 1, 1, self.num_action_repeat)
        return torch.cat([z, a], dim=3)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # The checks protect the positional embedding, laid out at construction
        # as num_hist frames of seq_tokens positions; the mask below is built
        # from the fused input itself.
        if z.shape[2] != self.num_tokens:
            raise ValueError(
                f"Predictor was sized for {self.num_tokens} tokens/frame but received "
                f"{z.shape[2]}: the encoder's build-time num_tokens disagrees with its "
                "runtime output, so the positional embeddings would silently misalign."
            )
        if z.shape[1] > self.num_hist:
            raise ValueError(
                f"Predictor conditions on at most num_hist={self.num_hist} frames, got "
                f"{z.shape[1]}: the positional embeddings cover no more."
            )
        if a.shape[:2] != z.shape[:2] or a.shape[2] != 1 or a.shape[3] != self.action_emb_dim:
            raise ValueError(
                f"Expected action embeddings ({z.shape[0]}, {z.shape[1]}, 1, "
                f"{self.action_emb_dim}) aligned with the latents, got {tuple(a.shape)}"
            )
        fused = self.fuse(z, a)
        t, tokens = fused.shape[1], fused.shape[2]
        mask = block_causal_mask(tokens, t, device=fused.device)
        x = rearrange(fused, "b t p d -> b (t p) d")
        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.dropout(x)
        x = (
            self.transformer(x, mask, return_pre_norm=True) - x
            if self.skip is not None
            else self.transformer(x, mask)
        )
        x = rearrange(x, "b (t p) d -> b t p d", t=t)
        delta = x[:, :, : self.num_tokens, : self.dim]
        return self.skip(z) + self.skip_gate * delta if self.skip is not None else delta

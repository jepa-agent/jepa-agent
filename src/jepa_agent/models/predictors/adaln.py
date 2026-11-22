# Ported from lucas-maes/le-wm (MIT): ARPredictor + ConditionalBlock + pred_proj.
"""LeWM's predictor: a causal AdaLN-zero transformer plus a BatchNorm MLP.

Frames carry one latent token each, conditioned per frame by the action
embedding at the same width; the transformer is causal over the history, and
``pred_proj`` refines every output token independently. The blocks reuse
:mod:`jepa_agent.models.predictors.vit`'s ``Attention``/``FeedForward`` — the
reference's own modules are identical (an internal affine LayerNorm, unbiased
qkv, ``dim_head**-0.5`` scaling) — with the causal mask passed as a bool mask.
"""

import torch
from torch import nn

from jepa_agent.models.base import Predictor
from jepa_agent.models.predictors.vit import Attention, FeedForward, block_causal_mask


class ConditionalBlock(nn.Module):
    """One AdaLN-zero block: attention and MLP modulated by the conditioning.

    The modulation is a zero-initialised projection of ``c``, so at init every
    gate is zero and the block is the identity.
    """

    def __init__(
        self,
        dim: int,
        *,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(modulation.weight)  # AdaLN-zero: every block starts as the identity
        nn.init.zeros_(modulation.bias)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), modulation)

    def forward(self, x: torch.Tensor, c: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(self.norm1(x) * (1 + scale_msa) + shift_msa, mask)
        x = x + gate_mlp * self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
        return x


class ConditionalTransformer(nn.Module):
    """The reference's ``ARPredictor``: causal AdaLN-zero blocks over ``(b, t, dim)``.

    The reference's input/cond/output projections are ``nn.Identity`` when the
    dims match — the only case this constructor builds, since the predictor
    requires ``action_emb_dim == dim``.
    """

    def __init__(
        self,
        *,
        num_frames: int,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.layers = nn.ModuleList(
            ConditionalBlock(dim, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """``x, c: (b, t, dim)``; causal over ``t``."""
        t = x.shape[1]
        if t > self.num_frames:
            raise ValueError(
                f"Predictor conditions on at most num_hist={self.num_frames} frames, got "
                f"{t}: the positional embeddings cover no more."
            )
        mask = block_causal_mask(1, t, device=x.device)
        x = x + self.pos_embedding[:, :t]
        x = self.dropout(x)
        for block in self.layers:
            x = block(x, c, mask)
        return self.norm(x)


class AdaLNPredictor(Predictor):
    """One causal step of LeWM's latent dynamics over single-token frames.

    Args:
        num_tokens: observation tokens per frame; must be 1.
        dim: width of those tokens.
        action_emb_dim: width of the action embedding; must equal ``dim`` — the
            conditioning enters the blocks at the latent width.
        num_hist / num_pred: the training window.
        depth / heads / dim_head / mlp_dim / dropout / emb_dropout: the
            transformer's geometry.
        proj_hidden_dim: ``pred_proj``'s hidden width.
    """

    def __init__(
        self,
        *,
        num_tokens: int,
        dim: int,
        action_emb_dim: int,
        num_hist: int = 3,
        num_pred: int = 1,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        proj_hidden_dim: int = 2048,
    ) -> None:
        super().__init__()
        if num_tokens != 1:
            raise ValueError(
                f"AdaLNPredictor predicts one token per frame, got num_tokens={num_tokens}"
            )
        if action_emb_dim != dim:
            raise ValueError(
                f"AdaLNPredictor conditions at the latent width: action_emb_dim="
                f"{action_emb_dim} != dim={dim}"
            )
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.num_tokens = num_tokens
        self.dim = dim
        self.action_emb_dim = action_emb_dim
        self.transformer = ConditionalTransformer(
            num_frames=num_hist,
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )
        self.pred_proj = nn.Sequential(
            nn.Linear(dim, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.GELU(),
            nn.Linear(proj_hidden_dim, dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """``z (b, t, 1, d)`` latents + ``a (b, t, 1, d)`` action embeddings,
        aligned per frame -> ``(b, t, 1, d)`` latents one step ahead. Causal in
        eval mode; in train mode ``pred_proj``'s BatchNorm pools over every
        frame of the batch, as in the reference."""
        if z.shape[2] != self.num_tokens:
            raise ValueError(
                f"Predictor was sized for {self.num_tokens} tokens/frame but received "
                f"{z.shape[2]}: the encoder's build-time num_tokens disagrees with its "
                "runtime output."
            )
        if a.shape[:2] != z.shape[:2] or a.shape[2] != 1 or a.shape[3] != self.action_emb_dim:
            raise ValueError(
                f"Expected action embeddings ({z.shape[0]}, {z.shape[1]}, 1, "
                f"{self.action_emb_dim}) aligned with the latents, got {tuple(a.shape)}"
            )
        b, t = z.shape[:2]
        x = self.transformer(z.squeeze(2), a.squeeze(2))
        x = self.pred_proj(x.flatten(0, 1))
        return x.unflatten(0, (b, t)).unsqueeze(2)

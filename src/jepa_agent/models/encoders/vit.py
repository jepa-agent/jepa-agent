# Ported architecture from HF transformers' ViT and lucas-maes/le-wm (both MIT).
"""A from-scratch ViT encoder: the HF ``ViTModel`` (no pooler) plus a projector.

``backbone`` is a behavior-equivalent reimplementation of HuggingFace's
``ViTModel`` — same patch embed, CLS token, positional embedding, pre-LN
blocks, and initialization — returning the CLS token after the final
LayerNorm. ``projector`` is LeWM's BatchNorm MLP. Input frames arrive as
``(b, t, 3, H, W)`` in [-1, 1] (our ``default_transform``) and are mapped to
LeWM's ImageNet-normalized input in float32.
"""

import torch
import torch.nn.functional as F
from torch import nn

from jepa_agent.models.base import Encoder

# ImageNet channel statistics of LeWM's input pipeline.
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class ViTAttention(nn.Module):
    """Multi-head self-attention with separate biased q/k/v projections."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"ViT width {width} is not divisible by {heads} heads")
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        shape = (b, n, self.heads, self.head_dim)
        q, k, v = (
            t.view(shape).transpose(1, 2) for t in (self.query(x), self.key(x), self.value(x))
        )
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)  # no mask, no dropout
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.output(out)


class ViTMLP(nn.Module):
    def __init__(self, width: int, mlp_ratio: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, mlp_ratio * width)
        self.fc2 = nn.Linear(mlp_ratio * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class ViTBlock(nn.Module):
    """One pre-LN block: ``x + attn(LN(x)); x + mlp(LN(x))``."""

    def __init__(self, width: int, heads: int, mlp_ratio: int, eps: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, eps=eps)
        self.attention = ViTAttention(width, heads)
        self.mlp_norm = nn.LayerNorm(width, eps=eps)
        self.mlp = ViTMLP(width, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class ViTBackbone(nn.Module):
    """The ViT itself: patch conv + CLS, pre-LN blocks, final LayerNorm."""

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        width: int,
        depth: int,
        heads: int,
        mlp_ratio: int,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}")
        self.image_size = image_size
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, 1 + (image_size // patch_size) ** 2, width))
        self.blocks = nn.ModuleList(
            ViTBlock(width, heads, mlp_ratio, layer_norm_eps) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width, eps=layer_norm_eps)
        # HF ViT's _init_weights: truncated-normal weights and embeddings, zero biases.
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(n, 3, H, W)`` frames -> the ``(n, width)`` CLS token after the final norm."""
        h, w = x.shape[-2:]
        if (h, w) != (self.image_size, self.image_size):
            raise ValueError(
                f"ViT was sized for {self.image_size}x{self.image_size} frames, got {h}x{w}: "
                "positional embeddings are not interpolated"
            )
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (n, patches, width)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class ViTEncoder(Encoder):
    """``(b, t, 3, H, W)`` frames in [-1, 1] -> ``(b, t, 1, emb_dim)`` CLS tokens.

    Args:
        image_size / patch_size / width / depth / heads: the ViT geometry; the
            defaults are the LeWM model (ViT-tiny at 224px).
        mlp_ratio: block MLP width as a multiple of ``width``.
        layer_norm_eps: every LayerNorm's eps, as in HF ViT.
        proj_hidden_dim / emb_dim: the projector MLP's hidden width and output.
    """

    def __init__(
        self,
        *,
        image_size: int = 224,
        patch_size: int = 14,
        width: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: int = 4,
        layer_norm_eps: float = 1e-12,
        proj_hidden_dim: int = 2048,
        emb_dim: int = 192,
    ) -> None:
        super().__init__()
        self.backbone = ViTBackbone(
            image_size=image_size,
            patch_size=patch_size,
            width=width,
            depth=depth,
            heads=heads,
            mlp_ratio=mlp_ratio,
            layer_norm_eps=layer_norm_eps,
        )
        self.projector = nn.Sequential(
            nn.Linear(width, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.GELU(),
            nn.Linear(proj_hidden_dim, emb_dim),
        )
        self.image_size = image_size
        self.emb_dim = emb_dim
        self.num_tokens = 1
        self.name = "vit"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        frames = x.flatten(0, 1).float()
        frames = frames * 0.5 + 0.5  # [-1, 1] -> [0, 1]
        mean = frames.new_tensor(_MEAN).view(1, 3, 1, 1)
        std = frames.new_tensor(_STD).view(1, 3, 1, 1)
        frames = ((frames - mean) / std).to(self.backbone.patch_embed.weight.dtype)
        out = self.projector(self.backbone(frames))
        return out.unflatten(0, (b, t)).unsqueeze(2)

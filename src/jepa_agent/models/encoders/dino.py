"""DINOv2 encoder: frozen torch.hub backbone with optional trainable projector."""

import logging
from typing import Any

import torch
from torch import nn
from torchvision import transforms

from jepa_agent.models.base import Encoder

logger = logging.getLogger(__name__)

_DECODER_SCALE = 16  # spatial stride of the pixel decoders' token grid


class DinoV2Encoder(Encoder):
    """Frozen DINOv2 patch (or CLS) tokens, optionally through a projector.

    Inputs are resized so the patch grid is ``image_size // 16`` per side, the
    stride the pixel decoders reconstruct from; ``num_tokens`` follows from
    that grid and the projector, and is final at construction so the
    predictor can be sized before any forward pass.
    """

    def __init__(
        self,
        name: str,
        feature_key: str,
        projector: str = "none",
        projector_config: nn.Module | None = None,
        image_size: int = 224,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.name = name
        self.base_model = torch.hub.load("facebookresearch/dinov2", name)
        self.base_model.requires_grad_(False)  # backbone is always frozen
        self.feature_key = feature_key
        self.emb_dim = int(self.base_model.num_features)
        self.patch_size = int(self.base_model.patch_size)
        self.projector_name = projector
        self.projector: nn.Module | None = None

        grid = image_size // _DECODER_SCALE
        self.input_size = grid * self.patch_size
        self.resize = transforms.Resize(self.input_size, antialias=True)

        if feature_key == "x_norm_patchtokens":
            self.num_tokens = grid**2
            if projector in ("channel", "global"):
                if projector_config is None:
                    raise ValueError(f"projector_config is required when projector='{projector}'")
                self.projector = projector_config
                proj: Any = self.projector
                self.emb_dim = int(proj.out_dim)
                self.num_tokens = int(proj.grid_size(grid)) ** 2
            elif projector != "none":
                raise ValueError(f"Unknown projector '{projector}'; use none, channel, or global")
        elif feature_key == "x_norm_clstoken":
            if projector != "none":
                raise ValueError("projectors apply to patch tokens only")
            self.num_tokens = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) -> (b, t, num_tokens, emb_dim)."""
        b, t = x.shape[:2]
        x = self.resize(x.flatten(0, 1))
        emb = self.base_model.forward_features(x)[self.feature_key]
        if self.projector is not None:
            n, c = emb.shape[1], emb.shape[2]
            h = w = int(n**0.5)
            if h * w != n:
                raise ValueError(f"Expected square number of tokens, got N={n}")
            emb = emb.view(-1, h, w, c).permute(0, 3, 1, 2).contiguous()  # [B, C, h, w]
            emb = self.projector(emb)  # [B, tokens, out_dim]
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)  # CLS token -> one token per frame
        return emb.unflatten(0, (b, t))

"""DINOv2 patch tokens through a trainable projector: the temporal-straightening encoders."""

from typing import Any

import torch
from torch import nn

from jepa_agent.models.encoders.dino import DinoV2Encoder


class ProjectedDinoV2Encoder(DinoV2Encoder):
    """Frozen DINOv2 patch tokens through a trainable projector.

    ``ChannelProjector`` keeps the token grid and changes its width
    (``model/encoder=dino_channel``); ``GlobalProjector`` pools it into one token
    or a tiny grid (``model/encoder=dino_global``). The projector fixes
    ``emb_dim`` and ``num_tokens`` at construction through its ``out_dim`` and
    ``grid_size``. The backbone stays frozen; ``train_encoder`` governs the
    projector. With a latent cache the projector trains on the cached patch tokens
    (:meth:`encode_cached`). Extra keyword arguments are the yaml's interpolation
    anchors (``projector_out_dim``, ``hidden_dim``, ...) and are ignored.
    """

    def __init__(
        self,
        name: str,
        projector: nn.Module,
        image_size: int = 224,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, feature_key="x_norm_patchtokens", image_size=image_size)
        self.projector = projector
        proj: Any = projector
        self.emb_dim = int(proj.out_dim)
        self.num_tokens = int(proj.grid_size(self.grid)) ** 2

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Resized frames ``(n, 3, H, W)`` -> projected tokens ``(n, num_tokens, emb_dim)``."""
        return self.head(self.backbone(x))

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        """Patch tokens ``(n, h * w, c)`` -> projected tokens ``(n, num_tokens, emb_dim)``."""
        n_tok, c = emb.shape[1], emb.shape[2]
        h = w = int(n_tok**0.5)
        if h * w != n_tok:
            raise ValueError(f"Expected a square token grid, got {n_tok} tokens")
        grid = emb.view(-1, h, w, c).permute(0, 3, 1, 2).contiguous()  # (n, c, h, w)
        return self.projector(grid)  # (n, num_tokens, out_dim)

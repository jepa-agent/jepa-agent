"""DINOv2 encoder: frozen torch.hub backbone with optional trainable projector."""

import logging
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)


class DinoV2Encoder(nn.Module):
    def __init__(
        self,
        name: str,
        feature_key: str,
        projector: str = "none",
        projector_config: nn.Module | None = None,
        agg_type: str = "flatten",
        agg_out_dim: int | None = None,
        agg_mlp_hidden_dim: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.name = name
        self.base_model = torch.hub.load("facebookresearch/dinov2", name)
        self.base_model.requires_grad_(False)  # backbone is always frozen
        self.feature_key = feature_key
        self.emb_dim: int = self.base_model.num_features
        self.projector_name = projector
        self.projector: nn.Module | None = None
        self.agg_type = agg_type
        self.agg_out_dim = agg_out_dim
        self.agg_mlp_hidden_dim = agg_mlp_hidden_dim
        if feature_key == "x_norm_patchtokens":
            self.latent_ndim = 2
            if projector in ("channel", "global"):
                if projector_config is None:
                    raise ValueError(f"projector_config is required when projector='{projector}'")
                self.projector = projector_config
                proj: Any = self.projector
                if projector == "global" and hasattr(proj, "head"):
                    self.emb_dim = proj.head.out_channels
                elif hasattr(proj, "conv_layers") and len(proj.conv_layers) > 0:
                    self.emb_dim = proj.conv_layers[-1].out_channels
                elif hasattr(proj, "head"):
                    self.emb_dim = proj.head.out_channels
                if projector == "global":
                    # The global projector pools the token grid to pool_hw^2
                    # tokens (one global token when pool_hw=1). latent_ndim must
                    # be final HERE: build_jepa_wm reads it before any forward
                    # to size the predictor's tokens-per-frame. Previously it
                    # was only finalized inside forward, leaving a fresh
                    # dino_global predictor sized for the full patch grid — its
                    # causal mask then degenerates silently (see predict()'s
                    # token-count check).
                    self.latent_ndim = 2 if int(getattr(proj, "pool_hw", 1)) > 1 else 1
            elif projector != "none":
                logger.warning(
                    "Unknown projector '%s' for patch tokens; proceeding without projector.",
                    projector,
                )
        elif feature_key == "x_norm_clstoken":
            self.latent_ndim = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

        self.patch_size: int | None = self.base_model.patch_size
        if self.agg_type == "mlp":
            self._agg_mlp_in_dim = 196 * int(self.emb_dim)
            self._agg_out_dim = (
                int(self.agg_out_dim) if self.agg_out_dim is not None else int(self.emb_dim)
            )
            self._agg_mlp_hidden_dim = (
                int(self.agg_mlp_hidden_dim)
                if self.agg_mlp_hidden_dim is not None
                else 4 * self._agg_out_dim
            )
            self.agg_mlp = nn.Sequential(
                nn.Linear(self._agg_mlp_in_dim, self._agg_mlp_hidden_dim),
                nn.ReLU(),
                nn.Linear(self._agg_mlp_hidden_dim, self._agg_mlp_hidden_dim),
                nn.ReLU(),
                nn.Linear(self._agg_mlp_hidden_dim, self._agg_out_dim),
            )
            self.agg_post_norm = nn.LayerNorm(self._agg_out_dim)

    def agg(self, x: torch.Tensor) -> torch.Tensor:
        """Pool a (B, P, D) token grid into one vector per sample."""
        if self.agg_type == "mean":
            return x.mean(dim=1)
        x = x.contiguous().view(x.shape[0], -1)
        if self.agg_type == "flatten":
            return x
        if self.agg_type == "mlp":
            x = self.agg_mlp(x)
            return self.agg_post_norm(x)
        logger.warning(
            "Unknown agg_type '%s'. Expected 'mean', 'flatten', or 'mlp'.", self.agg_type
        )
        return x

    def forward(self, x: torch.Tensor, return_agg: bool = False) -> torch.Tensor:
        emb = self.base_model.forward_features(x)[self.feature_key]
        if self.projector is not None:
            b, n, c = emb.shape
            h = w = int(n**0.5)
            if h * w != n:
                raise ValueError(f"Expected square number of tokens, got N={n}")
            emb = emb.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()  # [B, C, 14, 14]
            if self.projector_name == "channel":
                emb = self.projector(emb)
                self.latent_ndim = 2
            elif self.projector_name == "global":
                emb = self.projector(emb)
                self.latent_ndim = 2 if emb.dim() == 3 else 1
        if return_agg and emb.dim() == 3:
            emb = self.agg(emb)
        if self.latent_ndim == 1:
            emb = emb.unsqueeze(1)  # dummy patch dim
        return emb

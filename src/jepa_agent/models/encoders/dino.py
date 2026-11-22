"""DINOv2 encoder as DINO-WM used it: a frozen torch.hub backbone, patch or CLS tokens."""

import logging

import torch
from torchvision import transforms

from jepa_agent.models.base import Encoder

logger = logging.getLogger(__name__)

_DECODER_SCALE = 16  # spatial stride of the pixel decoders' token grid
FEATURE_KEYS = ("x_norm_patchtokens", "x_norm_clstoken")


class DinoV2Encoder(Encoder):
    """Frozen DINOv2 backbone: the patch-token grid or the CLS token, nothing trainable.

    Inputs are resized so the patch grid is ``image_size // 16`` per side, the
    stride the pixel decoders reconstruct from; ``num_tokens`` follows from that
    grid and is final at construction, so the predictor can be sized before any
    forward pass. Subclasses that transform the tokens override :meth:`features`
    (see :class:`~jepa_agent.models.encoders.dino_projected.ProjectedDinoV2Encoder`).

    The backbone's tokens can be cached (:mod:`jepa_agent.data.latent_cache`):
    :meth:`frozen_features` computes them, :meth:`encode_cached` maps cached ones to the
    encoder's output, and :meth:`cache_identity` names what a cache must have been built
    with.
    """

    def __init__(
        self,
        name: str,
        feature_key: str = "x_norm_patchtokens",
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if feature_key not in FEATURE_KEYS:
            raise ValueError(f"Invalid feature key {feature_key!r}; use one of {FEATURE_KEYS}")
        self.name = name
        self.feature_key = feature_key
        self.base_model = torch.hub.load("facebookresearch/dinov2", name)
        self.base_model.requires_grad_(False)  # the backbone is always frozen
        self.emb_dim = int(self.base_model.num_features)
        self.patch_size = int(self.base_model.patch_size)
        self.grid = image_size // _DECODER_SCALE  # patch tokens per side
        self.input_size = self.grid * self.patch_size
        self.resize = transforms.Resize(self.input_size, antialias=True)
        self.num_tokens = self.grid**2 if feature_key == "x_norm_patchtokens" else 1
        # the backbone's own output, which a latent cache holds
        self.frozen_shape = (self.num_tokens, self.emb_dim)

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Resized frames ``(n, 3, H, W)`` -> backbone tokens ``(n, tokens, dim)``."""
        emb = self.base_model.forward_features(x)[self.feature_key]
        return emb.unsqueeze(1) if emb.dim() == 2 else emb  # CLS -> one token per frame

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Resized frames ``(n, 3, H, W)`` -> tokens ``(n, num_tokens, emb_dim)``."""
        return self.backbone(x)

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        """Backbone tokens ``(n, tokens, dim)`` -> the encoder's output (identity here)."""
        return emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) -> (b, t, num_tokens, emb_dim)."""
        b, t = x.shape[:2]
        return self.features(self.resize(x.flatten(0, 1))).unflatten(0, (b, t))

    def frozen_features(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) frames -> the backbone's ``(b, t, tokens, dim)``, what a latent
        cache stores."""
        b, t = x.shape[:2]
        return self.backbone(self.resize(x.flatten(0, 1))).unflatten(0, (b, t))

    def encode_cached(self, z: torch.Tensor) -> torch.Tensor:
        """Cached backbone tokens ``(b, t, tokens, dim)`` -> ``(b, t, num_tokens, emb_dim)``."""
        if z.ndim != 4 or tuple(z.shape[2:]) != self.frozen_shape:
            raise ValueError(
                f"cached latents must be (b, t, {self.frozen_shape[0]}, "
                f"{self.frozen_shape[1]}), got {tuple(z.shape)}"
            )
        b, t = z.shape[:2]
        return self.head(z.flatten(0, 1).float()).unflatten(0, (b, t))

    def cache_identity(self) -> dict[str, object]:
        """What a latent cache this encoder reads must have been built with."""
        return {
            "backbone": self.name,
            "feature_key": self.feature_key,
            "input_size": self.input_size,
        }

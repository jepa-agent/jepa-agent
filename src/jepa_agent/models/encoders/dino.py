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

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Resized frames ``(n, 3, H, W)`` -> tokens ``(n, num_tokens, emb_dim)``."""
        emb = self.base_model.forward_features(x)[self.feature_key]
        return emb.unsqueeze(1) if emb.dim() == 2 else emb  # CLS -> one token per frame

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) -> (b, t, num_tokens, emb_dim)."""
        b, t = x.shape[:2]
        return self.features(self.resize(x.flatten(0, 1))).unflatten(0, (b, t))

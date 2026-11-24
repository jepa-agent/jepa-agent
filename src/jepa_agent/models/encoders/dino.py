"""DINOv2 encoder as DINO-WM used it: a frozen torch.hub backbone, patch or CLS tokens."""

import hashlib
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
    forward pass.

    A forward pass is two steps: :meth:`frozen_features`, the backbone's tokens, then
    :meth:`encode_frozen`, which runs the trainable part on them (:meth:`project`, the
    identity here; subclasses such as
    :class:`~jepa_agent.models.encoders.dino_projected.ProjectedDinoV2Encoder` override
    it). A feature cache (:mod:`jepa_agent.data.feature_cache`) stores the first step's
    output, so training on it takes the same path as training on frames;
    :meth:`cache_identity` names what such a cache must have been built with.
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
        # the backbone's own output, which a feature cache holds
        self.frozen_shape = (self.num_tokens, self.emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) -> (b, t, num_tokens, emb_dim)."""
        return self.encode_frozen(self.frozen_features(x))

    def frozen_features(self, x: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) frames -> the backbone's ``(b, t, tokens, dim)``, what a feature
        cache stores."""
        b, t = x.shape[:2]
        emb = self.base_model.forward_features(self.resize(x.flatten(0, 1)))[self.feature_key]
        emb = emb.unsqueeze(1) if emb.dim() == 2 else emb  # CLS -> one token per frame
        return emb.unflatten(0, (b, t))

    def encode_frozen(self, z: torch.Tensor) -> torch.Tensor:
        """Backbone tokens ``(b, t, tokens, dim)``, computed or cached ->
        ``(b, t, num_tokens, emb_dim)``."""
        if z.ndim != 4 or tuple(z.shape[2:]) != self.frozen_shape:
            raise ValueError(
                f"backbone tokens must be (b, t, {self.frozen_shape[0]}, "
                f"{self.frozen_shape[1]}), got {tuple(z.shape)}"
            )
        b, t = z.shape[:2]
        # cached tokens are float16: compute in the encoder's own dtype (float32, or bf16
        # under a planner's bf16-full), as the backbone's tokens are
        dtype = next(self.parameters()).dtype
        return self.project(z.flatten(0, 1).to(dtype)).unflatten(0, (b, t))

    def project(self, emb: torch.Tensor) -> torch.Tensor:
        """Backbone tokens ``(n, tokens, dim)`` -> the encoder's output: the identity for
        the plain backbone."""
        return emb

    def cache_identity(self) -> dict[str, object]:
        """What a feature cache this encoder reads must have been built with: the backbone,
        its token type and input size, and the sha256 of its weights, so a cache does not
        pair with the same backbone name under other weights."""
        return {
            "backbone": self.name,
            "feature_key": self.feature_key,
            "input_size": self.input_size,
            "weights_sha256": self._weights_sha256(),
        }

    def _weights_sha256(self) -> str:
        """Computed each time: a checkpoint may load other weights after construction. The
        raw bytes of each tensor, so bf16 weights, which numpy cannot hold, hash too."""
        digest = hashlib.sha256()
        for key, value in sorted(self.base_model.state_dict().items()):
            digest.update(key.encode())
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(raw.numpy().tobytes())
        return digest.hexdigest()

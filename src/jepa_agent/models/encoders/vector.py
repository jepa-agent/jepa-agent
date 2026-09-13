"""Vector encoders for actions and proprioception: ``(b, t, dim) -> (b, t, 1, emb_dim)``."""

from typing import Any

import torch
from torch import nn

from jepa_agent.models.base import Encoder, Modality


class ProprioceptiveEmbedding(Encoder):
    """Conv1d patch embedding over time with optional LayerNorm.

    Serves both streams; ``modality`` names which one (``PROPRIO`` by default,
    ``ACTION`` when built as the action encoder).
    """

    def __init__(
        self,
        num_frames: int = 16,
        tubelet_size: int = 1,
        in_chans: int = 8,
        emb_dim: int = 384,
        use_layernorm: bool = True,
        modality: Modality | str = Modality.PROPRIO,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.num_tokens = 1
        self.modalities = (Modality(modality),)

        self.patch_embed = nn.Conv1d(
            in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size
        )
        self.norm = nn.LayerNorm(emb_dim) if use_layernorm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.norm(x).unsqueeze(2)

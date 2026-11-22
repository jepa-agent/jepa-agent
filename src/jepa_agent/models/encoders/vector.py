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


class ActionEmbedder(Encoder):
    """LeWM's action embedder: a Conv1d over time, then a small SiLU MLP.

    ``in_chans`` is the concatenated frameskip action vector (frameskip *
    action_dim), as the trajectory slicer emits it. Torch default init, like the
    reference.
    """

    def __init__(
        self,
        *,
        in_chans: int = 10,
        emb_dim: int = 192,
        smoothed_dim: int = 10,
        mlp_scale: int = 4,
        modality: Modality | str = Modality.ACTION,
    ) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.num_tokens = 1
        self.modalities = (Modality(modality),)
        self.patch_embed = nn.Conv1d(in_chans, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.patch_embed.weight.dtype)
        x = self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.embed(x).unsqueeze(2)


class IdentityEmbedding(Encoder):
    """The vector itself as one token, ``(b, t, dim) -> (b, t, 1, dim)``: the action
    tokenizer of a model whose predictor consumes the action vector unembedded (TD-MPC2).
    ``emb_dim`` is ``in_chans``; passing another value is an error, not a projection.
    ``scale`` divides the vector first: a model whose internals work in a unit
    range maps the repo's normalized actions onto it here.
    """

    def __init__(
        self,
        in_chans: int,
        emb_dim: int | None = None,
        modality: Modality | str = Modality.ACTION,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        if emb_dim not in (None, in_chans):
            raise ValueError(f"IdentityEmbedding keeps the width: emb_dim={emb_dim} != {in_chans}")
        if scale <= 0:
            raise ValueError(f"IdentityEmbedding scale must be positive, got {scale}")
        self.in_chans = in_chans
        self.emb_dim = in_chans
        self.num_tokens = 1
        self.modalities = (Modality(modality),)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / self.scale if self.scale != 1.0 else x).unsqueeze(2)

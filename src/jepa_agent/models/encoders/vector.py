"""Vector encoders: actions and proprioception, (b, t, dim) -> (b, t, emb_dim)."""

from typing import Any

import torch
from torch import nn


class ProprioceptiveEmbedding(nn.Module):
    """Conv1d patch embedding over time with optional LayerNorm."""

    def __init__(
        self,
        num_frames: int = 16,
        tubelet_size: int = 1,
        in_chans: int = 8,
        emb_dim: int = 384,
        use_layernorm: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.in_chans = in_chans
        self.emb_dim = emb_dim

        self.patch_embed = nn.Conv1d(
            in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size
        )
        self.norm = nn.LayerNorm(emb_dim) if use_layernorm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.norm(x)


class DummyRepeatActionEncoder(nn.Module):
    """Parameter-free tokenizer: tile the raw vector to ``emb_dim`` and zero-pad."""

    def __init__(
        self, in_chans: int, emb_dim: int, use_layernorm: bool = True, **kwargs: Any
    ) -> None:
        super().__init__()
        self.name = "dummy_repeat"
        self.latent_ndim = 1
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.fc = nn.Linear(in_chans, 1)  # unused; keeps the module non-empty
        self.norm = nn.LayerNorm(emb_dim) if use_layernorm else nn.Identity()

    def forward(self, act: torch.Tensor) -> torch.Tensor:
        """(b, t, act_dim) -> (b, t, emb_dim)."""
        b, t, act_dim = act.shape
        num_repeat = self.emb_dim // act_dim
        processed_act = torch.zeros([b, t, self.emb_dim], device=act.device, dtype=act.dtype)
        processed_act[:, :, : num_repeat * act_dim] = act.repeat(1, 1, num_repeat)
        return self.norm(processed_act)

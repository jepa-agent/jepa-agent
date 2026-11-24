"""Pixel decoding and display of several camera views stacked on the channel axis."""

from collections.abc import Mapping

import torch
from einops import rearrange

from jepa_agent.models.base import Decoder, Modality


class ViewsDecoder(Decoder):
    """``decoder`` run on each of ``views`` camera views, whose visual tokens follow one
    another in equal blocks (a ``TOKEN`` :class:`~jepa_agent.models.encoders.ConcatEncoder`
    over channel slices). The views' frames are stacked on the channel axis in view
    order, as the views stack in the observation: ``(b, t, views * 3, H, W)``."""

    def __init__(self, decoder: Decoder, views: int) -> None:
        super().__init__(trainable=decoder.trainable)
        if views < 2:
            raise ValueError(f"ViewsDecoder decodes several views, got {views}")
        self.decoder = decoder
        self.views = views

    def check_tokens(self, num_tokens: int) -> None:
        if num_tokens % self.views:
            raise ValueError(
                f"ViewsDecoder splits the visual tokens into {self.views} equal views, got "
                f"{num_tokens} tokens"
            )
        self.decoder.check_tokens(num_tokens // self.views)

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        """visual ``(b, t, views * n, d)`` -> ``(b, t, views * 3, H, W)``."""
        blocks = z[Modality.VISUAL].unflatten(2, (self.views, -1)).unbind(2)
        return torch.cat([self.decoder({**z, Modality.VISUAL: v}) for v in blocks], dim=2)


def tile_views(frames: torch.Tensor) -> torch.Tensor:
    """RGB views stacked on the channel axis ``(..., v * 3, H, W)``, side by side
    ``(..., 3, H, v * W)`` for display; three-channel frames pass through."""
    if frames.shape[-3] == 3 or frames.shape[-3] % 3:
        return frames
    return rearrange(frames, "... (v c) h w -> ... c h (v w)", c=3)

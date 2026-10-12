"""TD-MPC2's observation encoder: pixels -> one SimNorm latent token per frame.

:class:`TDMPC2Encoder` is a repo :class:`~jepa_agent.models.base.Encoder` with
``num_tokens = 1`` and ``emb_dim = latent_dim``: a visual ``trunk`` produces
tokens, which are flattened and projected through two ``NormedLinear`` layers
into a SimNorm latent — the original design's encoder tail. The trunk is any
visual :class:`~jepa_agent.models.base.Encoder`: :class:`ConvTrunk`, the
original shift-augmented conv stack (``tdmpc2/encoder=conv``), or a JEPA
recipe such as ``dino_channel`` (``tdmpc2/encoder=dino``), so both model
families can see identical visual features. TD-MPC2 sees pixels only; the
datasets' proprioception is not read.

:func:`~jepa_agent.models.tdmpc2.model.build_tdmpc2` injects ``latent_dim`` and
``simnorm_dim`` at construction; the trunk recipe carries ``image_size``.
:class:`SimNorm` (the latent's simplicial normalization, also the predictor's
output activation) and :class:`RandomShiftsAug` (the conv trunk's augmentation)
are TD-MPC2's own layers and live here; the MLP blocks are shared in
:mod:`jepa_agent.models.layers`.
"""

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from jepa_agent.models.base import Encoder, Modality
from jepa_agent.models.layers import NormedLinear, weight_init


class SimNorm(nn.Module):
    """Simplicial normalization: softmax over groups of ``dim`` latent units."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim).softmax(dim=-1)
        return x.view(*shape)


class RandomShiftsAug(nn.Module):
    """Random-shift image augmentation (bilinear resample of a replicate-padded
    frame). Always on, as in the original: TD-MPC2 encodes shifted frames when
    acting as well as when training; ``pad=0`` disables it."""

    def __init__(self, pad: int = 3) -> None:
        super().__init__()
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return x
        b, _, h, w = x.shape
        padding = (self.pad,) * 4
        x = F.pad(x, padding, "replicate")
        eps_h = 1.0 / (h + 2 * self.pad)
        eps_w = 1.0 / (w + 2 * self.pad)
        arange_h = torch.linspace(
            -1.0 + eps_h, 1.0 - eps_h, h + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:h]
        arange_w = torch.linspace(
            -1.0 + eps_w, 1.0 - eps_w, w + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:w]
        grid = torch.stack(
            [arange_w.unsqueeze(0).expand(h, -1), arange_h.unsqueeze(1).expand(-1, w)], dim=-1
        )
        grid = grid.unsqueeze(0).expand(b, -1, -1, -1)
        shift = torch.randint(0, 2 * self.pad + 1, (b, 1, 1, 2), device=x.device, dtype=x.dtype)
        shift *= torch.tensor([2.0 * eps_w, 2.0 * eps_h], device=x.device, dtype=x.dtype)
        return F.grid_sample(x, grid + shift, padding_mode="zeros", align_corners=False)


class ConvTrunk(Encoder):
    """The original TD-MPC2 pixel trunk: random-shift augmentation, the original's
    pixel range, a shallow conv stack, flattened into one token per frame."""

    def __init__(self, image_size: int, num_channels: int = 32, shift_pad: int = 3) -> None:
        super().__init__()
        if image_size < 40:
            raise ValueError(f"the conv trunk needs image_size >= 40, got {image_size}")
        self.aug = RandomShiftsAug(shift_pad)
        self.conv = nn.Sequential(
            nn.Conv2d(3, num_channels, 7, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_channels, num_channels, 5, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_channels, num_channels, 3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_channels, num_channels, 3, stride=1),
            nn.Flatten(),
        )
        with torch.no_grad():
            self.emb_dim = int(self.conv(torch.zeros(1, 3, image_size, image_size)).shape[-1])
        self.num_tokens = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """frames ``(b, t, 3, H, W)`` in [-1, 1] (the shared transform) ->
        ``(b, t, 1, emb_dim)``. The convs see [-0.5, 0.5], the original's
        ``x / 255 - 0.5`` on uint8 frames."""
        b, t = x.shape[:2]
        features = self.conv(self.aug(x.flatten(0, 1)) * 0.5)
        return features.view(b, t, 1, -1)


class Conv512Trunk(Encoder):
    """The original's pixel-path shape at 224 px: stride-2 convs sized so a frame
    flattens to exactly the latent width (4 x 4 x 32 = 512 with the default kernels),
    so SimNorm applies to the conv features directly, with no projection and no
    LayerNorm in between, as the original does at 64 px (where its four convs flatten
    to 512). Random-shift augmentation and the [-0.5, 0.5] pixel range as in
    :class:`ConvTrunk`; ReLU between convs, none after the last."""

    def __init__(
        self,
        image_size: int,
        num_channels: int = 32,
        shift_pad: int = 3,
        kernels: tuple[int, ...] = (7, 5, 3, 3, 5),
    ) -> None:
        super().__init__()
        self.aug = RandomShiftsAug(shift_pad)
        layers: list[nn.Module] = []
        in_channels = 3
        for i, kernel in enumerate(kernels):
            if i:
                layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(in_channels, num_channels, kernel, stride=2))
            in_channels = num_channels
        layers.append(nn.Flatten())
        self.conv = nn.Sequential(*layers)
        try:
            with torch.no_grad():
                self.emb_dim = int(self.conv(torch.zeros(1, 3, image_size, image_size)).shape[-1])
        except RuntimeError as err:
            raise ValueError(
                f"the 512-feature trunk's kernels {kernels} do not fit image_size={image_size}"
            ) from err
        self.num_tokens = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """frames ``(b, t, 3, H, W)`` in [-1, 1] -> ``(b, t, 1, emb_dim)``; the convs
        see [-0.5, 0.5] like :class:`ConvTrunk`."""
        b, t = x.shape[:2]
        features = self.conv(self.aug(x.flatten(0, 1)) * 0.5)
        return features.view(b, t, 1, -1)


class TDMPC2Encoder(Encoder):
    """A visual trunk's tokens, flattened and projected to one SimNorm token per
    frame: the flat latent TD-MPC2's dynamics and value heads consume.

    ``trunk`` is any visual :class:`~jepa_agent.models.base.Encoder`; the
    projection is sized from its declared ``num_tokens * emb_dim``. ``direct=True``
    applies SimNorm to the trunk features themselves, with no projection and no
    LayerNorm (the original's pixel path; the trunk must already yield
    ``latent_dim`` features, e.g. :class:`Conv512Trunk` at 224 px). Only the
    projection is initialized here — the trunk owns its weights (a pretrained
    backbone keeps them). Pixels only: the obs dict's other streams are ignored.
    """

    def __init__(
        self,
        latent_dim: int,
        trunk: Encoder,
        enc_dim: int = 256,
        simnorm_dim: int = 8,
        direct: bool = False,
    ) -> None:
        super().__init__()
        if latent_dim % simnorm_dim:
            raise ValueError(f"latent_dim={latent_dim} not divisible by simnorm_dim={simnorm_dim}")
        self.trunk = trunk
        width = int(trunk.num_tokens) * int(trunk.emb_dim)
        if direct:
            if width != latent_dim:
                raise ValueError(
                    f"direct=True needs a trunk with {latent_dim} features, got {width}"
                )
            self.project = nn.Sequential(SimNorm(simnorm_dim))
        else:
            self.project = nn.Sequential(
                NormedLinear(width, enc_dim),
                NormedLinear(enc_dim, latent_dim, act=SimNorm(simnorm_dim)),
            )
        self.project.apply(weight_init)
        self.emb_dim = latent_dim
        self.num_tokens = 1

    def forward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """obs dict (visual ``(b, t, 3, H, W)`` in [-1, 1]) -> ``(b, t, 1, latent_dim)``."""
        tokens = self.trunk(obs[Modality.VISUAL])  # (b, t, p, d)
        return self.project(tokens.flatten(2)).unsqueeze(2)

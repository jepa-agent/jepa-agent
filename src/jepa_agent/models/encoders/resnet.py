"""ResNet encoders: a pretrained torchvision resnet18 and from-scratch variants.

All take ``(b, t, 3, H, W)`` frames and return ``(b, t, num_tokens, emb_dim)``.
"""

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from jepa_agent.models.base import Encoder


def _frames(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """(b, t, 3, H, W) -> ((b*t, 3, H, W), (b, t))."""
    b, t = x.shape[:2]
    return x.flatten(0, 1), (b, t)


class ResNet18Encoder(Encoder):
    """Pretrained torchvision resnet18 pooled into a single global token."""

    def __init__(self, pretrained: bool = True, unit_norm: bool = False) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])
        self.flatten = nn.Flatten()
        self.pretrained = pretrained
        self.normalize = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        self.unit_norm = unit_norm

        self.emb_dim = 512
        self.num_tokens = 1
        self.name = "resnet"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, bt = _frames(x)
        out = self.flatten(self.resnet(self.normalize(x * 0.5 + 0.5)))
        if self.unit_norm:
            out = F.normalize(out, p=2, dim=-1)
        return out.unflatten(0, bt).unsqueeze(2)


class ResBlock(nn.Module):
    """Residual block with BatchNorm + LeakyReLU; assumes square images."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        resample: str | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.resample = resample
        self.skip: nn.Module
        self.conv1: nn.Module
        self.conv2: nn.Module

        padding = int((kernel_size - 1) / 2)

        if resample == "down":
            self.skip = nn.Sequential(
                nn.AvgPool2d(2, stride=2),
                nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding),
            )
            self.conv1 = nn.Conv2d(input_dim, input_dim, kernel_size, padding=padding, bias=False)
            self.conv2 = nn.Sequential(
                nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding),
                nn.MaxPool2d(2, stride=2),
            )
            self.bn1 = nn.BatchNorm2d(input_dim)
            self.bn2 = nn.BatchNorm2d(output_dim)
        elif resample is None:
            self.skip = nn.Conv2d(input_dim, output_dim, 1)
            self.conv1 = nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding, bias=False)
            self.conv2 = nn.Conv2d(output_dim, output_dim, kernel_size, padding=padding)
            self.bn1 = nn.BatchNorm2d(output_dim)
            self.bn2 = nn.BatchNorm2d(output_dim)

        self.leakyrelu1 = nn.LeakyReLU()
        self.leakyrelu2 = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (self.input_dim == self.output_dim) and self.resample is None:
            idnty = x
        else:
            idnty = self.skip(x)

        residual = self.conv1(x)
        residual = self.bn1(residual)
        residual = self.leakyrelu1(residual)

        residual = self.conv2(residual)
        residual = self.bn2(residual)
        residual = self.leakyrelu2(residual)

        return idnty + residual


class SmallResNet(Encoder):
    """From-scratch resnet pooled into a single global token."""

    def __init__(self, dim: int = 512, pool: str = "flatten") -> None:
        """``pool="flatten"`` flattens the 256x7x7 map of a 224x224 input into the
        projection; ``pool="avg"`` averages the final map over space, so any input
        size works (the paper's Reacher encoder, at 128x128)."""
        super().__init__()
        if pool not in ("flatten", "avg"):
            raise ValueError(f"pool must be 'flatten' or 'avg', got {pool!r}")
        self.hw = 224
        self.name = "small_resnet"
        self.emb_dim = dim
        self.num_tokens = 1

        # 3x224x224 -> 256x7x7
        self.rb1 = ResBlock(3, 16, 3, resample="down")
        self.rb2 = ResBlock(16, 32, 3, resample="down")
        self.rb3 = ResBlock(32, 64, 3, resample="down")
        self.rb4 = ResBlock(64, 128, 3, resample="down")
        self.rb5 = ResBlock(128, 256, 3, resample="down")

        # Identity has no parameters, so flatten checkpoints keep their state dict
        self.pool = nn.AdaptiveAvgPool2d(1) if pool == "avg" else nn.Identity()
        self.flat = nn.Flatten()
        self.projection = nn.Sequential(
            nn.Linear(256 if pool == "avg" else 256 * 7 * 7, 512),
            nn.GELU(),
            nn.Linear(512, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, bt = _frames(x)
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        out = self.projection(self.flat(self.pool(x)))
        return out.unflatten(0, bt).unsqueeze(2)


class ResNetSpatial(Encoder):
    """From-scratch resnet keeping a token grid at stride 16 (14x14 at 224px)."""

    def __init__(self, dim: int = 512, image_size: int = 224) -> None:
        super().__init__()
        self.image_size = image_size
        self.name = "resnet_spatial"
        self.emb_dim = dim
        self.num_tokens = (image_size // 16) ** 2  # four stride-2 stages

        self.rb1_down = ResBlock(3, 32, 3, resample="down")  # 112x112
        self.rb1 = ResBlock(32, 32, 3, resample=None)
        self.rb2_down = ResBlock(32, 64, 3, resample="down")  # 56x56
        self.rb2 = ResBlock(64, 64, 3, resample=None)
        self.rb3_down = ResBlock(64, 128, 3, resample="down")  # 28x28
        self.rb3 = ResBlock(128, 128, 3, resample=None)
        self.rb4_down = ResBlock(128, 256, 3, resample="down")  # 14x14
        self.rb4 = ResBlock(256, 256, 3, resample=None)
        self.rb5 = ResBlock(256, dim, 3, resample=None)

        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, bt = _frames(x)
        x = self.rb1_down(x)
        x = self.rb1(x)
        x = self.rb2_down(x)
        x = self.rb2(x)
        x = self.rb3_down(x)
        x = self.rb3(x)
        x = self.rb4_down(x)
        x = self.rb4(x)
        x = self.rb5(x)
        out = x.flatten(2).transpose(1, 2).contiguous()  # (B, 196, dim)
        out = self.post_norm(out)
        return out.unflatten(0, bt)


class GeM(nn.Module):
    """Generalized mean pooling with learnable p (p=1 avg, p -> inf max)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), (1, 1)).pow(1.0 / self.p)


def _num_groups(c: int) -> int:
    return min(32, max(1, c // 4))


class ResBlockV2(nn.Module):
    """Residual block with GroupNorm + GELU."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        resample: str | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.resample = resample
        self.skip: nn.Module
        self.conv1: nn.Module
        self.conv2: nn.Module

        padding = (kernel_size - 1) // 2

        if resample == "down":
            self.skip = nn.Sequential(
                nn.AvgPool2d(2, stride=2),
                nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding),
            )
            self.conv1 = nn.Conv2d(input_dim, input_dim, kernel_size, padding=padding, bias=False)
            self.conv2 = nn.Sequential(
                nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding),
                nn.MaxPool2d(2, stride=2),
            )
            self.norm1 = nn.GroupNorm(_num_groups(input_dim), input_dim)
            self.norm2 = nn.GroupNorm(_num_groups(output_dim), output_dim)
        else:
            self.skip = (
                nn.Conv2d(input_dim, output_dim, 1) if input_dim != output_dim else nn.Identity()
            )
            self.conv1 = nn.Conv2d(input_dim, output_dim, kernel_size, padding=padding, bias=False)
            self.conv2 = nn.Conv2d(output_dim, output_dim, kernel_size, padding=padding)
            self.norm1 = nn.GroupNorm(_num_groups(output_dim), output_dim)
            self.norm2 = nn.GroupNorm(_num_groups(output_dim), output_dim)

        self.act1 = nn.GELU()
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idnty = x if (self.input_dim == self.output_dim and self.resample is None) else self.skip(x)
        residual = self.conv1(x)
        residual = self.norm1(residual)
        residual = self.act1(residual)
        residual = self.conv2(residual)
        residual = self.norm2(residual)
        residual = self.act2(residual)
        return idnty + residual


class SmallResNetGeM(Encoder):
    """ResBlockV2 backbone with learnable GeM pooling into a single global token."""

    def __init__(self, dim: int = 384, gem_p: float = 3.0) -> None:
        super().__init__()
        self.name = "small_resnet_gem"
        self.emb_dim = dim
        self.num_tokens = 1

        self.rb1 = ResBlockV2(3, 32, 3, resample="down")
        self.rb2 = ResBlockV2(32, 64, 3, resample="down")
        self.rb3 = ResBlockV2(64, 128, 3, resample="down")
        self.rb4 = ResBlockV2(128, 256, 3, resample="down")
        self.rb5 = ResBlockV2(256, 512, 3, resample="down")

        self.gem = GeM(p=gem_p)
        self.flat = nn.Flatten()
        self.projection = nn.Sequential(
            nn.Linear(512, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, bt = _frames(x)
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        out = self.projection(self.flat(self.gem(x)))
        return out.unflatten(0, bt).unsqueeze(2)

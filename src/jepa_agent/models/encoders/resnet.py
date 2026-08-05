"""ResNet encoders: a pretrained torchvision resnet18 and from-scratch variants."""

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from jepa_agent.models.encoders.base import last_child_parameters


class ResNet18Encoder(nn.Module):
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

        self.latent_ndim = 1
        self.emb_dim = 512
        self.patch_size: int | None = None
        self.name = "resnet"

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        return last_child_parameters(self, last_layer_only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = len(x.shape)
        orig_shape = x.shape
        if dims == 3:
            x = x.unsqueeze(0)
        elif dims > 4:
            x = x.reshape(-1, *orig_shape[-3:])
        x = self.normalize(x)
        out = self.resnet(x)
        out = self.flatten(out)
        if self.unit_norm:
            out = F.normalize(out, p=2, dim=-1)
        if dims == 3:
            out = out.squeeze(0)
        elif dims > 4:
            out = out.reshape(*orig_shape[:-3], -1)
        return out.unsqueeze(1)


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


class SmallResNet(nn.Module):
    """From-scratch resnet pooled into a single global token."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.hw = 224
        self.name = "small_resnet"
        self.emb_dim = dim
        self.latent_ndim = 1
        self.patch_size: int | None = None

        # 3x224x224 -> 256x7x7
        self.rb1 = ResBlock(3, 16, 3, resample="down")
        self.rb2 = ResBlock(16, 32, 3, resample="down")
        self.rb3 = ResBlock(32, 64, 3, resample="down")
        self.rb4 = ResBlock(64, 128, 3, resample="down")
        self.rb5 = ResBlock(128, 256, 3, resample="down")

        self.flat = nn.Flatten()
        self.projection = nn.Sequential(
            nn.Linear(256 * 7 * 7, 512),
            nn.GELU(),
            nn.Linear(512, dim),
            nn.LayerNorm(dim),
        )

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        return last_child_parameters(self, last_layer_only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = len(x.shape)
        orig_shape = x.shape
        if dims == 3:
            x = x.unsqueeze(0)
        elif dims > 4:
            x = x.reshape(-1, *orig_shape[-3:])
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        out = self.flat(x)
        out = self.projection(out)
        out = out.unsqueeze(1)  # (B, 1, dim) dummy patch dim

        if dims == 3:
            out = out.squeeze(0)
        elif dims > 4:
            out = out.reshape(*orig_shape[:-3], 1, -1)
        return out


class ResNetSpatial(nn.Module):
    """From-scratch resnet keeping a 14x14 token grid, with an ``agg`` head."""

    def __init__(
        self,
        dim: int = 512,
        agg_type: str = "flatten",
        agg_out_dim: int | None = None,
        agg_mlp_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.hw = 224
        self.name = "resnet_spatial"
        self.emb_dim = dim
        self.latent_ndim = 2
        self.patch_size: int | None = None
        self.agg_type = agg_type
        self.agg_out_dim = agg_out_dim
        self.agg_mlp_hidden_dim = agg_mlp_hidden_dim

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
        self.num_tokens = (self.hw // 16) ** 2

        if self.agg_type == "mlp":
            self._agg_mlp_in_dim = self.num_tokens * int(self.emb_dim)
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
        if self.agg_type == "mean":
            return x.mean(dim=1)
        x = x.contiguous().view(x.shape[0], -1)
        if self.agg_type == "flatten":
            return x
        if self.agg_type == "mlp":
            x = self.agg_mlp(x)
            return self.agg_post_norm(x)
        return x

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        return last_child_parameters(self, last_layer_only)

    def forward(self, x: torch.Tensor, return_agg: bool = False) -> torch.Tensor:
        dims = len(x.shape)
        orig_shape = x.shape
        if dims == 3:
            x = x.unsqueeze(0)
        elif dims > 4:
            x = x.reshape(-1, *orig_shape[-3:])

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
        latent_ndim = 2

        if return_agg and out.dim() == 3:
            out = self.agg(out)
            latent_ndim = 1

        if latent_ndim == 1:
            out = out.unsqueeze(1)  # dummy patch dim

        if dims == 3:
            out = out.squeeze(0)
        elif dims > 4:
            if latent_ndim == 1:
                out = out.reshape(*orig_shape[:-3], 1, -1)
            else:
                out = out.reshape(*orig_shape[:-3], self.num_tokens, -1)
        return out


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


class SmallResNetGeM(nn.Module):
    """ResBlockV2 backbone with learnable GeM pooling into a single global token."""

    def __init__(self, dim: int = 384, gem_p: float = 3.0) -> None:
        super().__init__()
        self.name = "small_resnet_gem"
        self.emb_dim = dim
        self.latent_ndim = 1
        self.patch_size: int | None = None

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

    def tta_parameters(self, last_layer_only: bool = True) -> list[nn.Parameter]:
        return last_child_parameters(self, last_layer_only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = len(x.shape)
        orig_shape = x.shape
        if dims == 3:
            x = x.unsqueeze(0)
        elif dims > 4:
            x = x.reshape(-1, *orig_shape[-3:])
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        x = self.gem(x)
        out = self.flat(x)
        out = self.projection(out)
        out = out.unsqueeze(1)
        if dims == 3:
            out = out.squeeze(0)
        elif dims > 4:
            out = out.reshape(*orig_shape[:-3], 1, -1)
        return out

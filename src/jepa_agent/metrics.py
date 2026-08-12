"""Image-quality metrics: PSNR/SSIM via scikit-image, LPIPS via pip ``lpips``.

Inputs are ``(B, 3, H, W)`` tensors in the visual transform's output range
``[-1, 1]``. LPIPS models are cached per (net, device) instead of being rebuilt
per call. Values are logged metrics only — LPIPS differs slightly from the
vendored implementation it replaces (different backbone weights), and SSIM/PSNR
follow scikit-image's conventions.

Requires the ``[eval]`` extra (``lpips``, ``scikit-image``).
"""

from functools import lru_cache

import torch


def _to_unit_numpy(img: torch.Tensor):
    """(B, 3, H, W) in [-1, 1] -> (B, H, W, 3) float64 numpy in [0, 1]."""
    img = img.detach().float().clamp(-1, 1).add(1).div(2)
    return img.permute(0, 2, 3, 1).cpu().numpy().astype("float64")


@lru_cache(maxsize=4)
def _lpips_model(net: str, device: str):
    import lpips as lpips_pkg

    model = lpips_pkg.LPIPS(net=net, verbose=False).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Batch-mean peak signal-to-noise ratio (dB); ``inf`` for identical images."""
    from skimage.metrics import peak_signal_noise_ratio

    a, b = _to_unit_numpy(img1), _to_unit_numpy(img2)
    return float(
        sum(peak_signal_noise_ratio(x, y, data_range=1.0) for x, y in zip(a, b, strict=True))
        / len(a)
    )


def ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Batch-mean structural similarity in [-1, 1] (1 = identical)."""
    from skimage.metrics import structural_similarity

    a, b = _to_unit_numpy(img1), _to_unit_numpy(img2)
    return float(
        sum(
            structural_similarity(x, y, channel_axis=-1, data_range=1.0)
            for x, y in zip(a, b, strict=True)
        )
        / len(a)
    )


@torch.no_grad()
def lpips(img1: torch.Tensor, img2: torch.Tensor, net: str = "vgg") -> float:
    """Batch-mean LPIPS distance (0 = identical). Downloads backbone weights on
    first use; the model is cached per (net, device) afterwards."""
    model = _lpips_model(net, str(img1.device))
    return float(model(img1, img2).mean())


def eval_images(
    img1: torch.Tensor, img2: torch.Tensor, *, lpips_net: str = "vgg"
) -> dict[str, float]:
    """All image metrics between two ``(B, 3, H, W)`` batches in [-1, 1].

    Returns ``{"l1", "mse", "psnr", "ssim", "lpips"}`` as batch-mean floats.
    """
    return {
        "l1": float((img1 - img2).abs().mean()),
        "mse": float(((img1 - img2) ** 2).mean()),
        "psnr": psnr(img1, img2),
        "ssim": ssim(img1, img2),
        "lpips": lpips(img1, img2, net=lpips_net),
    }

"""Training-time visualization: prediction/reconstruction sample grids."""

from pathlib import Path

import torch
from einops import rearrange
from torchvision.utils import save_image

from jepa_agent.utils.trajdict import sample_tensors


def plot_imgs(imgs: torch.Tensor, num_columns: int, img_name: str | Path) -> None:
    save_image(imgs, str(img_name), nrow=num_columns, normalize=True, value_range=(-1, 1))


def plot_samples(
    gt_imgs: torch.Tensor,
    pred_imgs: torch.Tensor | None,
    reconstructed_gt_imgs: torch.Tensor,
    *,
    num_pred: int,
    out_path: str | Path,
    num_samples: int = 2,
) -> None:
    """Grid of ground-truth / predicted / reconstructed frames.

    gt_imgs, reconstructed_gt_imgs: (b, num_hist + num_pred, 3, H, W);
    pred_imgs: (b, num_hist, 3, H, W) or None (its rows are filled with blanks).
    """
    device = gt_imgs.device
    num_frames = gt_imgs.shape[1]
    gt_s, pred_s, recon_s = sample_tensors(
        [gt_imgs, pred_imgs, reconstructed_gt_imgs],
        num_samples,
        indices=list(range(num_samples))[: gt_imgs.shape[0]],
    )
    assert gt_s is not None and recon_s is not None
    num_samples = min(num_samples, gt_s.shape[0])

    # fill in blank images for the unpredicted leading frames
    if pred_s is not None:
        pred_s = torch.cat(
            (
                torch.full((num_samples, num_pred, *pred_s.shape[2:]), -1, device=device),
                pred_s,
            ),
            dim=1,
        )
    else:
        pred_s = torch.full(gt_s.shape, -1, device=device)

    pred_flat = rearrange(pred_s, "b t c h w -> (b t) c h w")
    gt_flat = rearrange(gt_s, "b t c h w -> (b t) c h w")
    recon_flat = rearrange(recon_s, "b t c h w -> (b t) c h w")
    imgs = torch.cat([gt_flat, pred_flat, recon_flat], dim=0)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plot_imgs(imgs, num_columns=num_samples * num_frames, img_name=out_path)

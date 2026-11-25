"""Training-time evaluations: latent prediction error slices, open-loop
rollouts, and the prediction/reconstruction sample grids."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torchvision.utils import save_image

from jepa_agent.data.trajdict import sample_tensors, slice_trajdict_with_t
from jepa_agent.models.base import Modality, WorldModel
from jepa_agent.models.heads.views import tile_views

log = logging.getLogger(__name__)

DECODER = "decoder"


def err_eval_single[K: str](
    z_pred: Mapping[K, torch.Tensor], z_tgt: Mapping[K, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Per-modality MSE between prediction and target split dicts."""
    return {str(k): F.mse_loss(z_pred[k], z_tgt[k]) for k in z_pred if k in z_tgt}


def err_eval[K: str](
    z_out: Mapping[K, torch.Tensor], z_tgt: Mapping[K, torch.Tensor], *, num_pred: int
) -> dict[str, torch.Tensor]:
    """Prediction error over the full window, the predicted frames, and the next frame.

    z_out/z_tgt: ``encoder.split`` dicts, ``{visual: (b, n_hist, p, d), proprio: ...}``.
    """
    z_out_t = dict(z_out)
    z_tgt_t = dict(z_tgt)
    logs = {}
    slices: dict[str, tuple[int, int | None]] = {
        "full": (0, None),
        "pred": (-num_pred, None),
        "next1": (-num_pred, -num_pred + 1),
    }
    for name, (start_idx, end_idx) in slices.items():
        z_out_slice = slice_trajdict_with_t(z_out_t, start_idx=start_idx, end_idx=end_idx)
        z_tgt_slice = slice_trajdict_with_t(z_tgt_t, start_idx=start_idx, end_idx=end_idx)
        z_err = err_eval_single(z_out_slice, z_tgt_slice)
        logs.update({f"z_{k}_err_{name}": v for k, v in z_err.items()})
    return logs


@torch.no_grad()
def openloop_rollout(
    model: WorldModel,
    dset: Any,
    *,
    frameskip: int,
    num_hist: int,
    seed: int,
    device: torch.device | str,
    plotting_dir: str | Path | None = None,
    tag: str = "",
    num_rollout: int = 10,
    rand_start_end: bool = True,
    min_horizon: int = 2,
) -> dict[str, float]:
    """Autoregressive rollout error against the encoded endpoint of dataset segments.

    Rolls out from both ``num_hist`` context frames and a single frame
    (``_1framestart``). Sampling reseeds the global numpy RNG for a fixed
    evaluation set per epoch, as the original training code did.
    """
    np.random.seed(seed)  # noqa: NPY002 -- deliberate: fixed eval segments across epochs
    min_horizon = min_horizon + num_hist
    logs: dict[str, list[torch.Tensor]] = {}

    # rollout with both num_hist and 1 frame as context
    num_past = [(num_hist, ""), (1, "_1framestart")]

    for idx in range(num_rollout):
        if len(dset) == 0:
            raise ValueError("open-loop rollout requires a non-empty dataset")
        start, horizon = 0, 0
        obs: dict[str, torch.Tensor] = {}
        act = torch.empty(0)
        random_attempts = min(max(len(dset) * 2, 100), 1000)
        for attempt in range(random_attempts + len(dset)):
            traj_idx = (
                np.random.randint(0, len(dset))  # noqa: NPY002
                if attempt < random_attempts
                else attempt - random_attempts
            )
            obs, act, _state, _info = dset[traj_idx]
            act = act.to(device)
            n_obs = next(iter(obs.values())).shape[0]  # frames and/or frozen features
            if rand_start_end:
                if n_obs > min_horizon * frameskip + 1:
                    start = np.random.randint(  # noqa: NPY002
                        0, n_obs - min_horizon * frameskip - 1
                    )
                else:
                    start = 0
                max_horizon = (n_obs - start - 1) // frameskip
                if max_horizon >= min_horizon:
                    horizon = np.random.randint(  # noqa: NPY002
                        min_horizon, max_horizon + 1
                    )
                    break
            else:
                start = 0
                horizon = (n_obs - 1) // frameskip
                break
        else:
            required_frames = min_horizon * frameskip + 1
            raise ValueError(
                "open-loop rollout requires at least one trajectory with "
                f"{required_frames} observations; dataset has no eligible trajectory"
            )

        for k in obs:
            obs[k] = obs[k][start : start + horizon * frameskip + 1 : frameskip]
        act = act[start : start + horizon * frameskip]
        act = rearrange(act, "(h f) d -> h (f d)", f=frameskip)

        obs_g = {k: v[-1].unsqueeze(0).unsqueeze(0).to(device) for k, v in obs.items()}
        z_g = model.encoder.split(model.encode(obs_g))
        actions = act.unsqueeze(0)

        for n_past, postfix in num_past:
            obs_0 = {k: v[:n_past].unsqueeze(0).to(device) for k, v in obs.items()}
            z = model.rollout(obs_0, actions)
            z_obses = model.encoder.split(z)
            z_obs_last = slice_trajdict_with_t(dict(z_obses), start_idx=-1, end_idx=None)
            div_loss = err_eval_single(z_obs_last, z_g)

            for k, value in div_loss.items():
                logs.setdefault(f"z_{k}_err_rollout{postfix}", []).append(value)

            if DECODER in model.heads and plotting_dir is not None and Modality.VISUAL in obs:
                visuals = model.decode(z)  # (1, T, views * 3, H, W)
                imgs = torch.cat([obs[Modality.VISUAL], visuals[0].cpu()], dim=0)
                Path(plotting_dir).mkdir(parents=True, exist_ok=True)
                plot_imgs(
                    imgs,
                    num_columns=obs[Modality.VISUAL].shape[0],
                    img_name=Path(plotting_dir) / f"{tag}_{idx}{postfix}.png",
                )

    return {
        key: float(sum(v.item() for v in values) / len(values))
        for key, values in logs.items()
        if values
    }


def plot_imgs(imgs: torch.Tensor, num_columns: int, img_name: str | Path) -> None:
    """``imgs`` (n, c, H, W); several camera views on the channel axis sit side by side."""
    imgs = tile_views(imgs)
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

    gt_imgs, reconstructed_gt_imgs: (b, num_hist + num_pred, c, H, W);
    pred_imgs: (b, num_hist, c, H, W) or None (its rows are filled with blanks).
    Several camera views on the channel axis sit side by side.
    """
    gt_imgs, reconstructed_gt_imgs = tile_views(gt_imgs), tile_views(reconstructed_gt_imgs)
    pred_imgs = None if pred_imgs is None else tile_views(pred_imgs)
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

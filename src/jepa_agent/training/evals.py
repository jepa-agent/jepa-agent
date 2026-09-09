"""Training-time evaluations: latent prediction error slices, open-loop
rollouts, and the prediction/reconstruction sample grids."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from einops import rearrange
from torchvision.utils import save_image

from jepa_agent.data.trajdict import sample_tensors, slice_trajdict_with_t

log = logging.getLogger(__name__)


def err_eval_single(
    model: Any,
    z_pred: Mapping[str, torch.Tensor | None],
    z_tgt: Mapping[str, torch.Tensor | None],
) -> dict[str, torch.Tensor]:
    """Per-modality MSE between prediction and target dicts (None entries skipped)."""
    logs = {}
    for k in z_pred:
        pred, tgt = z_pred[k], z_tgt[k]
        if pred is None or tgt is None:
            continue
        logs[k] = model.emb_criterion(pred, tgt)
    return logs


def err_eval(
    model: Any,
    z_out: dict[str, torch.Tensor | None],
    z_tgt: dict[str, torch.Tensor | None],
) -> dict[str, torch.Tensor]:
    """Prediction error over the full window, the predicted frames, and the next frame.

    z_out/z_tgt: {"visual": (b, n_hist, p, d), "proprio": ...} without action dims.
    """
    # drop absent modalities (proprio ablation) before slicing
    z_out_t: dict[str, torch.Tensor] = {k: v for k, v in z_out.items() if v is not None}
    z_tgt_t: dict[str, torch.Tensor] = {k: v for k, v in z_tgt.items() if v is not None}
    logs = {}
    slices = {
        "full": (None, None),
        "pred": (-model.num_pred, None),
        "next1": (-model.num_pred, -model.num_pred + 1),
    }
    for name, (start_idx, end_idx) in slices.items():
        z_out_slice = slice_trajdict_with_t(z_out_t, start_idx=start_idx, end_idx=end_idx)
        z_tgt_slice = slice_trajdict_with_t(z_tgt_t, start_idx=start_idx, end_idx=end_idx)
        z_err = err_eval_single(model, z_out_slice, z_tgt_slice)
        logs.update({f"z_{k}_err_{name}": v for k, v in z_err.items()})
    return logs


@torch.no_grad()
def openloop_rollout(
    model: Any,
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
            if rand_start_end:
                if obs["visual"].shape[0] > min_horizon * frameskip + 1:
                    start = np.random.randint(  # noqa: NPY002
                        0, obs["visual"].shape[0] - min_horizon * frameskip - 1
                    )
                else:
                    start = 0
                max_horizon = (obs["visual"].shape[0] - start - 1) // frameskip
                if max_horizon >= min_horizon:
                    horizon = np.random.randint(  # noqa: NPY002
                        min_horizon, max_horizon + 1
                    )
                    break
            else:
                start = 0
                horizon = (obs["visual"].shape[0] - 1) // frameskip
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
        z_g = model.encode_obs(obs_g)
        actions = act.unsqueeze(0)

        for n_past, postfix in num_past:
            obs_0 = {k: v[:n_past].unsqueeze(0).to(device) for k, v in obs.items()}
            z_obses, _z = model.rollout(obs_0, actions)
            # drop absent modalities (proprio ablation) before slicing
            z_obses = {k: v for k, v in z_obses.items() if v is not None}
            z_obs_last = slice_trajdict_with_t(z_obses, start_idx=-1, end_idx=None)
            div_loss = err_eval_single(model, z_obs_last, z_g)

            for k, value in div_loss.items():
                logs.setdefault(f"z_{k}_err_rollout{postfix}", []).append(value)

            if model.decoder is not None and plotting_dir is not None:
                visuals = model.decode_obs(z_obses)[0]["visual"]
                imgs = torch.cat([obs["visual"], visuals[0].cpu()], dim=0)
                Path(plotting_dir).mkdir(parents=True, exist_ok=True)
                plot_imgs(
                    imgs,
                    num_columns=obs["visual"].shape[0],
                    img_name=Path(plotting_dir) / f"{tag}_{idx}{postfix}.png",
                )

    return {
        key: float(sum(v.item() for v in values) / len(values))
        for key, values in logs.items()
        if values
    }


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

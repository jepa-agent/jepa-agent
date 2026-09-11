"""Open-loop imagination decoding vs ground truth: LPIPS / PSNR / SSIM / MSE per horizon.

For every window of a collection's held-out episodes: encode ``num_hist`` context
frames, roll the world model forward with the episode's own (normalized) actions,
decode the imagined latents at horizons 1..H, and score them against the ground-truth
frames of the same episode. A copy-last-context-frame baseline is scored with the
same metrics so the model's numbers have a floor to beat.

Needs a checkpoint whose model carries a decoder (the post-hoc decoder runs).

Usage::

    python scripts/openloop_decode_metrics.py \\
        --ckpt outputs/.../decoder/<run>/checkpoints/model_latest.pt \\
        --data_path <collections_root>/<collection> --splits val-expert \\
        --out outputs/.../openloop/<run>.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jepa_agent.data.envs.maniskill import ManiSkillDataset
from jepa_agent.data.transforms import default_transform
from jepa_agent.models.checkpoint import load_jepa_wm


def windows(dset: ManiSkillDataset, episodes: list[int], num_hist: int, horizon: int, stride: int):
    """(episode, start) pairs so that frames [start, start + num_hist + horizon) exist."""
    for e in episodes:
        last_start = dset.get_seq_length(e) - num_hist - horizon
        yield from ((e, t) for t in range(0, last_start + 1, stride))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--splits", nargs="+", default=["val-expert"])
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--stride", type=int, default=4, help="window start stride within an episode")
    p.add_argument("--batch", type=int, default=16, help="windows per forward pass")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_jepa_wm(args.ckpt, device=device)
    model.eval()
    if model.decoder is None:
        raise SystemExit(f"{args.ckpt}: model has no decoder; use a decoder-run checkpoint")
    num_hist = int(ckpt.config.num_hist)

    manifest = json.loads((Path(args.data_path) / "manifest.json").read_text())
    dset = ManiSkillDataset(
        env_name=manifest["env_name"], data_path=args.data_path, transform=default_transform(224)
    )
    ranges = {e["split"]: e["global_range"] for e in manifest["episode_index_map"]}
    episodes = [i for s in args.splits for i in range(ranges[s][0], ranges[s][1] + 1)]
    wins = list(windows(dset, episodes, num_hist, args.horizon, args.stride))

    import lpips as lpips_lib
    from skimage.metrics import structural_similarity

    lpips_model = lpips_lib.LPIPS(net="alex", verbose=False).to(device)

    sums: dict[str, np.ndarray] = {
        k: np.zeros(args.horizon) for k in ("mse", "psnr", "ssim", "lpips")
    }
    base_sums = {k: np.zeros(args.horizon) for k in sums}
    n = 0
    for lo in range(0, len(wins), args.batch):
        chunk = wins[lo : lo + args.batch]
        obs_0, acts, gt, last_ctx = [], [], [], []
        for e, t in chunk:
            obs, act, _state, _ = dset.get_frames(e, range(t, t + num_hist + args.horizon))
            obs_0.append({k: v[:num_hist] for k, v in obs.items()})
            acts.append(act[: num_hist + args.horizon])
            gt.append(obs["visual"][num_hist:])  # transformed, [-1, 1]
            last_ctx.append(obs["visual"][num_hist - 1])
        batch_obs = {
            k: torch.stack([o[k] for o in obs_0]).to(device) for k in obs_0[0] if k != "proprio"
        }
        batch_obs["proprio"] = torch.stack([o["proprio"] for o in obs_0]).to(device)
        z_obses, _ = model.rollout(batch_obs, torch.stack(acts).to(device))
        # z index num_hist - 1 + h is the horizon-h prediction of frame t + num_hist - 1 + h
        pred_z = {
            k: (v[:, num_hist : num_hist + args.horizon] if v is not None else None)
            for k, v in z_obses.items()
        }
        decoded = model.decode_obs(pred_z)[0]["visual"].clamp(-1, 1).cpu()  # (b, H, 3, h, w)
        gt_t = torch.stack(gt)  # (b, H, 3, h, w), [-1, 1]
        base_t = torch.stack(last_ctx)[:, None].expand_as(gt_t)  # copy-last baseline

        for name, pred in (("model", decoded), ("baseline", base_t)):
            tgt = sums if name == "model" else base_sums
            for h in range(args.horizon):
                a01 = (pred[:, h].numpy() + 1) / 2
                b01 = (gt_t[:, h].numpy() + 1) / 2
                mse = ((a01 - b01) ** 2).mean(axis=(1, 2, 3))
                tgt["mse"][h] += float(mse.sum())
                tgt["psnr"][h] += float((10 * np.log10(1.0 / np.maximum(mse, 1e-10))).sum())
                tgt["ssim"][h] += float(
                    sum(
                        structural_similarity(x, y, channel_axis=0, data_range=1.0)
                        for x, y in zip(a01, b01, strict=True)
                    )
                )
                d = lpips_model(pred[:, h].to(device), gt_t[:, h].to(device))
                tgt["lpips"][h] += float(d.sum().cpu())
        n += len(chunk)

    result = {
        "ckpt": args.ckpt,
        "data_path": args.data_path,
        "splits": args.splits,
        "n_windows": n,
        "horizons": list(range(1, args.horizon + 1)),
        "model": {k: (v / n).round(5).tolist() for k, v in sums.items()},
        "copy_last_baseline": {k: (v / n).round(5).tolist() for k, v in base_sums.items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("n_windows", "model", "copy_last_baseline")}))


if __name__ == "__main__":
    main()

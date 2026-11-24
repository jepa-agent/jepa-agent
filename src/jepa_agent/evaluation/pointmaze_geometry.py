"""Numerical and checkpoint helpers for the PointMaze geometry diagnostic."""

from pathlib import Path

import numpy as np

COST_BATCH_BYTES = 256 << 20
RANK_RTOL = 1e-6


def ridge(x, y, alpha=1.0):
    """Unstandardized sum-of-squares ridge with an unpenalized intercept."""
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    gram = xc.T @ xc + alpha * np.eye(x.shape[1])
    beta = np.linalg.lstsq(gram, xc.T @ (y - ym), rcond=None)[0]
    return beta, ym - xm @ beta


def encode_latent_frames(model, transform, raw, device, proprio=None):
    """split(encode) of one chunk of raw uint8 HWC frames; per-modality numpy.

    Returns the encoder's split views with the chunk axis leading: visual
    (n, p, d) and, when the encoder fuses proprio, proprio (n, 1, d_p). proprio
    is optional (n, d_in) rows fed to the proprio encoder; None substitutes
    zeros, which leaves the visual latent unchanged (proprio is concatenated
    after the visual encoder) and only misvalues split['proprio'].
    """
    import torch

    pixels = torch.from_numpy(np.asarray(raw)).permute(0, 3, 1, 2).float() / 255
    if transform is not None:
        pixels = transform(pixels)
    inputs = {"visual": pixels[None].to(device)}
    if proprio is not None:
        inputs["proprio"] = torch.as_tensor(
            np.asarray(proprio), dtype=torch.float32, device=device
        )[None]
    elif getattr(model.encoder, "has_proprio", False):
        width = model.encoder.proprio.in_chans
        inputs["proprio"] = torch.zeros(1, pixels.shape[0], width, device=device)
    with torch.inference_mode():
        split = model.encoder.split(model.encode(inputs))
    return {
        key: value[0].float().cpu().numpy() for key, value in split.items() if value is not None
    }


def load_run_config(run):
    """Read a legacy resolved config or the project scripts' Hydra run config.

    Hydra preserves interpolations, so environment variables such as DATASET_DIR
    must match training when loading its snapshot.
    """
    from omegaconf import OmegaConf

    path = Path(run) / "resolved_config.yaml"
    if not path.is_file():
        path = Path(run) / ".hydra" / "config.yaml"
    cfg = OmegaConf.load(path)
    OmegaConf.resolve(cfg)
    return cfg


def load_latent_model(run, checkpoint, device):
    """Resolve a run's saved config, rebuild its world model, and eval() it.

    Returns (config, transform, model, checkpoint state); the transform is the
    one the run trained with, exactly as the planning entry points rebuild a
    checkpoint from its run directory.
    """
    import hydra

    from jepa_agent.models.checkpoint import load_jepa_wm

    model, state = load_jepa_wm(checkpoint, device=device)
    cfg = load_run_config(run)
    transform = hydra.utils.instantiate(cfg.dataset.transform)
    model.eval()
    return cfg, transform, model, state


def ranks(x):
    """Average ranks, including ties; numpy-only Spearman implementation."""
    x = np.asarray(x)
    order = np.argsort(x, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(x[order])) + 1]
    ends = np.r_[starts[1:], len(x)]
    result = np.empty(len(x), dtype=float)
    result[order] = np.repeat((starts + ends - 1) / 2, ends - starts)
    return result


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return None
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / norm, -1, 1)) if norm > 1e-12 else None


def pair_costs(objective_fn, visual, pairs, proprio=None, batch_size=8192):
    """d_z per pair, computed by the objective the planner uses (mode `last`).

    visual: (n, p, d); proprio: (n, 1, d_p) or None. The anchor latent enters as
    the single predicted frame and the goal latent as the target, so the cost
    is exactly what CEM scores for a one-frame plan ending on the goal.
    """
    import torch

    width = int(np.prod(visual.shape[1:]))
    if proprio is not None:
        width += int(np.prod(proprio.shape[1:]))
    batch = max(1, min(int(batch_size), int(COST_BATCH_BYTES // max(4 * width, 4))))
    costs = np.empty(len(pairs), dtype=np.float64)
    for start in range(0, len(pairs), batch):
        anchors, goals = pairs[start : start + batch].T
        predicted = {
            "visual": torch.from_numpy(np.ascontiguousarray(visual[anchors, None])),
            "proprio": None,
        }
        target = {
            "visual": torch.from_numpy(np.ascontiguousarray(visual[goals, None])),
            "proprio": None,
        }
        if proprio is not None:
            predicted["proprio"] = torch.from_numpy(np.ascontiguousarray(proprio[anchors, None]))
            target["proprio"] = torch.from_numpy(np.ascontiguousarray(proprio[goals, None]))
        with torch.inference_mode():
            costs[start : start + batch] = objective_fn(predicted, target).cpu().numpy()
    return costs


def dual_ridge(x, targets, alpha):
    """The same ridge estimator through the n x n dual.

    Token-heavy latents never form a D x D Gram; x keeps its own dtype (the
    encoder's float32), only the intercept is widened to float64. The zero-
    regularization case cannot go through that kernel at all: it is the
    float32-rounded square of the design, so its null space fills with
    rounding noise that survives lstsq's machine-precision default (rcond
    = None), and the minimum-norm weights then fit that noise instead of the
    targets — tiled rank-deficient fit sets reported R^2 -8.3 where the
    direct solve gives ~0. The unregularized system is therefore solved on
    the centered design itself, whose own singular values separate its
    numerical rank, truncated at the readout's rank tolerance.
    """
    x, y = np.asarray(x), np.asarray(targets)
    xm, ym = x.mean(0), y.mean(0)
    centered, yc = x - xm, (y - ym).astype(x.dtype)
    if alpha:
        kernel = centered @ centered.T
        kernel.flat[:: len(kernel) + 1] += alpha
        beta = centered.T @ np.linalg.solve(kernel, yc)
    else:
        beta = np.linalg.lstsq(centered, yc, rcond=RANK_RTOL)[0]
    return beta, ym - xm.astype(np.float64) @ beta.astype(np.float64)


def readout_ridge(x, targets, alpha):
    """Primal ridge when the feature Gram is the smaller system, its dual otherwise."""
    if x.shape[1] <= len(x):
        return ridge(x, targets, alpha)
    return dual_ridge(x, targets, alpha)


def concordance_counts(costs, distances):
    """Pairwise agreement of two per-anchor candidate orderings.

    costs, distances: (n_anchors, n_candidates). Over each anchor row's
    candidate pairs: pairs whose true distances tie are dropped, equal costs
    count half, and a pair is concordant when the cost ordering matches the
    true-distance ordering.
    """
    cost_delta = costs[:, :, None] - costs[:, None, :]
    true_delta = distances[:, :, None] - distances[:, None, :]
    upper = np.triu(np.ones(true_delta.shape, dtype=bool), k=1)
    counted = upper & (true_delta != 0)
    return dict(
        anchor_rows=len(costs),
        pair_count=int(counted.sum()),
        concordant=int((counted & (cost_delta * true_delta > 0)).sum()),
        true_distance_tied_pairs=int((upper & (true_delta == 0)).sum()),
        latent_cost_tied_pairs=int((counted & (cost_delta == 0)).sum()),
    )


def add_counts(total, counts):
    """Sum concordance_counts dictionaries in place."""
    for key, value in counts.items():
        total[key] = total.get(key, 0) + value


def ranking_metrics(counts):
    """Concordance fraction from concordance_counts totals (cost ties count half)."""
    result = dict(counts)
    result["concordance"] = (
        (counts["concordant"] + 0.5 * counts["latent_cost_tied_pairs"]) / counts["pair_count"]
        if counts["pair_count"]
        else None
    )
    return result


def partial_spearman(costs, distances, control, rtol=1e-12):
    """Rank correlation controlling one covariate, with collinearity explicit.

    Residual variance at or below rtol of the original rank variance makes
    the partial correlation undefined, reported as None.
    """
    if len(costs) < 3:
        return None
    cost_ranks, distance_ranks = ranks(costs), ranks(distances)
    design = np.column_stack([np.ones(len(costs)), ranks(control)])
    residuals = [
        values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        for values in (cost_ranks, distance_ranks)
    ]
    if any(
        np.var(residual) <= rtol * np.var(original)
        for residual, original in zip(residuals, (cost_ranks, distance_ranks), strict=True)
    ):
        return None
    return correlation(*residuals)


def mean_defined(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def build_objective(alpha):
    """The planner's `last` objective, from the factory PlanningSession calls."""
    from jepa_agent.planning.objectives import create_objective_fn

    return create_objective_fn(alpha, 2.0, "last")

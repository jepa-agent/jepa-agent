"""PointMaze planner-cost geometry on sparsely sampled held-out tensor frames.

Reads a LeRobot v3.0 collection, local or on the Hub (such as
hf://jepa-agent/ja-benchmark/medmaze), or the legacy PointMazeDataset .pth
layout. A converted collection's val/ split is the seed-42 split the loader
computes on the legacy layout, written down in the same order, so both give the
same held-out frames. No dataset constructor, fingerprint, normalization scan,
or full episode materialization is performed. Legacy torch files without mmap
support must be converted before use. Distances describe a
point in free space for legacy configs; configured radii erode free space by
sphere-to-wall distance, with no diagonal corner cuts.

Random pairs use uniformly sampled anchors and up to --goals-per-anchor other
sampled frames, including cross-episode goals. All pairs exclude +/-2 model
steps within an episode. Distances in the subsets below are in maze cells
(physical distance / maze_scale). The geo<N> block keeps pairs with geodesic
>= --min-geodesic (default 3); it does not assert reachability in 50 steps.
Spearman uses average tie ranks; partial Spearman correlates rank residuals
after OLS on Euclidean ranks and an intercept. Concordance pools within-anchor
goal comparisons, drops true ties, and awards half credit for cost ties. kNN
overlap is mean |N_latent & N_xy|/k among all eligible encoded frames
(geo<N>: only goals that far), stable frame index breaks ties, and anchors
with fewer than k candidates are omitted. Wall crossing uses Euclidean <
--wall-max-euclidean and geodesic > --wall-min-geodesic (defaults 1 and 2);
"far" means strictly above the random finite-pair median cost. Empty subsets
and undefined metrics are null. The visual ridge readout reports mean per-axis
held-out R².

Normalized proprio requires --proprio-stats with the exact training mean/std;
without it visual costs remain available and proprio is explicitly skipped.
"""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

from jepa_agent.envs.pointmaze.env import MAZE_SPECS, WALL, parse_maze
from jepa_agent.evaluation import pointmaze_geometry as geometry


class MazeGrid:
    """8-connected cell-center graph; environment array axis 0 is physical x."""

    def __init__(self, maze, resolution=0.1, offset=-0.2, agent_radius=0.0, maze_scale=1.0):
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("grid resolution must be finite and positive")
        if not np.isfinite(maze_scale) or maze_scale <= 0:
            raise ValueError("maze_scale must be positive and finite")
        subdivisions = round(maze_scale / resolution)
        if subdivisions < 1 or not np.isclose(subdivisions * resolution, maze_scale):
            raise ValueError("grid resolution must divide one maze unit exactly")
        if not np.isfinite(agent_radius) or agent_radius < 0:
            raise ValueError("agent_radius must be finite and nonnegative")
        self.agent_radius = agent_radius
        self.resolution = resolution
        self.maze_scale = maze_scale
        self.free = np.repeat(np.repeat(maze != WALL, subdivisions, 0), subdivisions, 1)
        if agent_radius:
            # Euclidean distance to each wall box gives the sphere-center space.
            indices = np.argwhere(self.free)
            xy = (indices + 0.5) * resolution + maze_scale * (offset - 0.5)
            for center in maze_scale * (np.argwhere(maze == WALL) + offset):
                delta = np.maximum(np.abs(xy - center) - maze_scale / 2, 0)
                blocked = np.linalg.norm(delta, axis=1) < agent_radius - 1e-12
                self.free[tuple(indices[blocked].T)] = False
        self.indices = np.argwhere(self.free)
        if not len(self.indices):
            raise ValueError("maze contains no free cells")
        self.xy = (self.indices + 0.5) * resolution + maze_scale * (offset - 0.5)

    def snap(self, xy):
        if not np.isfinite(xy).all():
            raise ValueError("agent xy contains nonfinite coordinates")
        ids = [np.argmin(np.sum((self.xy - p) ** 2, axis=1)) for p in xy]
        return self.indices[ids], np.linalg.norm(self.xy[ids] - xy, axis=1)

    def distances(self, source):
        distances = np.full(self.free.shape, np.inf)
        source = tuple(source)
        distances[source] = 0
        queue = [(0.0, source)]
        while queue:
            distance, (x, y) = heapq.heappop(queue)
            if distance > distances[x, y]:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.free.shape[0] and 0 <= ny < self.free.shape[1]):
                    continue
                if not self.free[nx, ny]:
                    continue
                if dx and dy and not (self.free[nx, y] and self.free[x, ny]):
                    continue
                candidate = distance + self.resolution * np.hypot(dx, dy)
                if candidate < distances[nx, ny]:
                    distances[nx, ny] = candidate
                    heapq.heappush(queue, (candidate, (nx, ny)))
        return distances


def resolve_layout(cfg, override=None):
    """An explicit --layout wins; then the run's env.kwargs.maze; then known dataset names.
    Training configs can carry a stale env.kwargs.maze, so pass --layout for those runs."""
    name = override or cfg.get("env", {}).get("kwargs", {}).get("maze")
    if name is None:
        path = str(cfg.get("dataset", {}).get("data_path", "")).lower()
        name = Path(path).name
        if "point_maze_medium" in path or "medium" in name or "medmaze" in name:
            name = "medium"
        elif "umaze" in path or name == "point_maze":
            name = "u_maze"
        else:
            raise ValueError("cannot identify layout; pass --layout or set env.kwargs.maze")
    spec = MAZE_SPECS.get(name, name)
    return name, parse_maze(spec)


def mapped(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        raise ValueError(f"{path}: requires mmap-compatible torch.save format") from exc


def held_out_split(root, explicit):
    """The held-out LeRobot v3.0 split at ``root``, or None for the legacy .pth
    layout: a collection's ``val/`` split, which is the training loader's
    validation set, or one split an explicit validation path names."""
    from jepa_agent.data.lerobot import LeRobotV3Reader

    if (root / "meta" / "info.json").is_file():
        if not explicit:
            raise ValueError(
                f"{root} is one LeRobot split; point data_path at the collection "
                "that holds train/ and val/"
            )
        return LeRobotV3Reader(root)
    if (root / "val" / "meta" / "info.json").is_file():
        return LeRobotV3Reader(root / "val")
    return None


def source_episodes(reader):
    """Each episode's number in the source a converter read, when its sidecar
    records one for every episode; else the split's own positions."""
    sources = reader.episode_field("source_episode")
    if len(sources) == reader.num_episodes and all(isinstance(s, int) for s in sources):
        return sources
    return list(range(reader.num_episodes))


def load_frames(cfg, model, transform, args):
    """Select validation episodes using the training loader's exact seed-42 split."""
    import torch

    from jepa_agent.hub import resolve_data_path

    dataset = cfg.dataset
    explicit = args.valid_data or dataset.get("valid_data_path")
    root = Path(resolve_data_path(explicit or dataset.data_path)).expanduser()
    if explicit and root.resolve() == Path(dataset.data_path).expanduser().resolve():
        raise ValueError("explicit validation directory equals the training directory")
    reader = held_out_split(root, explicit)
    row_of = None  # LeRobot: the split's row of each episode, which is named by its source number
    if reader is not None:
        lengths = reader.episode_lengths
        states = reader.column("observation.state")
        # the training loader keeps the first n_rollout episodes of the val split
        n = min(len(lengths), dataset.get("n_rollout") or len(lengths))
        labels = source_episodes(reader)[:n]
        row_of = {int(label): row for row, label in enumerate(labels)}
        # the source numbers in split order: the legacy seed-42 permutation's tail
        episodes = np.asarray(labels)
    else:
        lengths = mapped(root / "seq_lengths.pth")
        states = mapped(root / "states.pth")
        n = min(len(lengths), dataset.get("n_rollout") or len(lengths))
        episodes = np.arange(n)
        if not explicit:
            episodes = torch.randperm(n, generator=torch.Generator().manual_seed(42)).numpy()
            episodes = episodes[int(dataset.get("split_ratio", 0.9) * n) :]
    rng = np.random.default_rng(args.seed)
    episodes = np.sort(rng.choice(episodes, min(len(episodes), args.max_episodes), replace=False))
    has_proprio = "proprio" in model.encoder.modalities
    stats = None
    if has_proprio and dataset.get("normalize_action", False):
        if args.proprio_stats:
            with np.load(args.proprio_stats) as data:
                stats = (data["proprio_mean"], data["proprio_std"])
            if not all(np.isfinite(v).all() for v in stats) or np.any(stats[1] <= 0):
                raise ValueError("proprio statistics must be finite with positive std")
        else:
            has_proprio = False
    parts: dict[str, list[np.ndarray]] = {
        key: [] for key in ("visual", "proprio", "xy", "heading", "episode", "step")
    }
    # Explicit schema/config detection avoids interpreting a legacy target x
    # column as heading. New collector manifests also support --valid-data.
    manifest_path = (reader.root.parent if reader is not None else root) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    ego = manifest.get("view", cfg.get("env", {}).get("kwargs", {}).get("view")) == "egocentric"
    if ego and states.shape[-1] < 7:
        raise ValueError("egocentric data requires xy, velocity, heading, and EMA velocity")
    records = []
    frameskip = int(cfg.get("frameskip", 1))
    for episode in episodes:
        row = int(episode) if row_of is None else row_of[int(episode)]
        length = int(lengths[row])
        size = (length + frameskip - 1) // frameskip
        steps = np.sort(rng.choice(size, min(size, args.frames_per_episode), replace=False))
        steps *= frameskip
        if not len(steps):
            continue
        episode_tensor = None
        if reader is None and not dataset.get("use_frame_files", False):
            episode_tensor = mapped(root / "obses" / f"episode_{episode:03d}.pth")
        for start in range(0, len(steps), args.chunk_size):
            block = steps[start : start + args.chunk_size]
            state = states[row, block].float().numpy()
            if reader is not None:
                raw = reader.frames(row, block)
            elif episode_tensor is None:
                raw = torch.stack(
                    [
                        mapped(root / "obses" / f"episode_{episode:03d}_frame_{step:03d}.pth")
                        for step in block
                    ]
                )
            else:
                raw = episode_tensor[block]
            proprio = state if has_proprio else None
            if proprio is not None and stats is not None:
                proprio = (proprio - stats[0]) / stats[1]
            if dataset.get("use_preprocessed", False):
                inputs = {"visual": raw[None].float().to(args.device)}
                if "proprio" in model.encoder.modalities:
                    p = (
                        proprio
                        if proprio is not None
                        else np.zeros((len(block), model.encoder.proprio.in_chans))
                    )
                    inputs["proprio"] = torch.as_tensor(p, device=args.device).float()[None]
                with torch.inference_mode():
                    split = model.encoder.split(model.encode(inputs))
                latent = {k: v[0].float().cpu().numpy() for k, v in split.items() if v is not None}
            else:
                latent = geometry.encode_latent_frames(
                    model, transform, raw.numpy(), args.device, proprio
                )
            parts["visual"].append(latent["visual"])
            if has_proprio:
                parts["proprio"].append(latent["proprio"])
            parts["xy"].append(state[:, :2])
            if ego:
                parts["heading"].append(state[:, 4])
            parts["episode"].append(np.full(len(block), episode))
            parts["step"].append(block)
        records.append(dict(episode=int(episode), stored_length=length, sampled_frames=len(steps)))
    if not parts["visual"]:
        raise ValueError("no held-out frames; provide --valid-data or check the dataset split")
    return (
        {k: np.concatenate(v) for k, v in parts.items() if v},
        dict(
            path=str(root),
            episodes=records,
            frameskip=frameskip,
            proprio_available=has_proprio,
            proprio_stats=str(args.proprio_stats),
            proprio_skipped=None
            if has_proprio
            else "no proprio encoder or normalized input requires --proprio-stats",
        ),
    )


def pair_metrics(costs, geodesic, euclidean, pairs):
    finite = np.isfinite(geodesic)
    costs, geodesic, euclidean, pairs = (v[finite] for v in (costs, geodesic, euclidean, pairs))
    counts = dict(
        anchor_rows=0,
        pair_count=0,
        concordant=0,
        true_distance_tied_pairs=0,
        latent_cost_tied_pairs=0,
    )
    for anchor in np.unique(pairs[:, 0]):
        selected = pairs[:, 0] == anchor
        geometry.add_counts(
            counts, geometry.concordance_counts(costs[selected][None], geodesic[selected][None])
        )
    return dict(
        n_pairs=len(costs),
        n_disconnected=int((~finite).sum()),
        spearman_geodesic=geometry.correlation(geometry.ranks(costs), geometry.ranks(geodesic)),
        spearman_euclidean=geometry.correlation(geometry.ranks(costs), geometry.ranks(euclidean)),
        partial_spearman_geodesic_given_euclidean=geometry.partial_spearman(
            costs, geodesic, euclidean
        ),
        goal_ranking=geometry.ranking_metrics(counts),
    )


def wall_crossing(costs, geodesic, euclidean, max_euclidean, min_geodesic):
    finite = np.isfinite(geodesic)
    subset = finite & (euclidean < max_euclidean) & (geodesic > min_geodesic)
    median = float(np.median(costs[finite])) if finite.any() else None
    return dict(
        n_pairs=int(subset.sum()),
        reference_median_cost=median,
        fraction_ranked_far=float(np.mean(costs[subset] > median)) if subset.any() else None,
    )


def xy_readout(frames, args, target="xy"):
    """Episode-held-out ridge; single trajectory uses halves with a two-step gap."""
    rng = np.random.default_rng(args.seed)
    episodes = rng.permutation(np.unique(frames["episode"]))
    if len(episodes) > 1:
        fit = np.flatnonzero(np.isin(frames["episode"], episodes[: len(episodes) // 2]))
        test = np.flatnonzero(~np.isin(frames["episode"], episodes[: len(episodes) // 2]))
        split = "episode halves"
    else:
        midpoint = np.median(frames["step"])
        fit = np.flatnonzero(frames["step"] < midpoint - 2 * args.frameskip)
        test = np.flatnonzero(frames["step"] > midpoint + 2 * args.frameskip)
        split = "chronological halves with +/-2 model-step gap"
    if len(fit) < 2 or len(test) < 2:
        return dict(r2_mean=None, r2_per_axis=[None, None], skipped="insufficient split frames")
    fit = rng.choice(fit, min(len(fit), args.readout_frames), replace=False)
    x = frames["visual"].reshape(len(frames["xy"]), -1)
    targets = (
        frames["xy"]
        if target == "xy"
        else np.column_stack([np.sin(frames["heading"]), np.cos(frames["heading"])])
    )
    beta, intercept = geometry.readout_ridge(x[fit], targets[fit], args.readout_alpha)
    truth = targets[test]
    mse = np.mean((x[test] @ beta + intercept - truth) ** 2, axis=0)
    variance = np.var(truth, axis=0)
    r2 = [float(1 - e / v) if v > 1e-20 else None for e, v in zip(mse, variance, strict=True)]
    return dict(
        r2_per_axis=r2,
        r2_mean=geometry.mean_defined(r2),
        n_fit=len(fit),
        n_test=len(test),
        split=split,
        ridge_alpha=args.readout_alpha,
        latent_variance_fraction=readout_variance_fraction(x[test], beta),
    )


def readout_variance_fraction(x, beta):
    """Held-out centered variance in the fitted readout's column space.

    Compute an orthonormal basis only for nonzero singular directions. XY and
    heading fractions can overlap; they are not an additive partition.
    """
    centered = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0, dtype=np.float64)
    total = float(np.sum(centered**2))
    if total <= 1e-20:
        return None
    u, s, _ = np.linalg.svd(beta, full_matrices=False)
    rank = int(np.sum(s > (s[0] * max(beta.shape) * np.finfo(s.dtype).eps))) if len(s) else 0
    return float(np.sum((centered @ u[:, :rank]) ** 2) / total)


def heading_readout(frames, args):
    if "heading" not in frames:
        return dict(r2_mean=None, r2_per_axis=[None, None], skipped="heading not stored")
    return dict(targets=["sin_heading", "cos_heading"], **xy_readout(frames, args, "heading"))


def analyze(frames, grid, args):
    rng = np.random.default_rng(args.seed)
    n = len(frames["xy"])
    anchors = np.sort(rng.choice(n, min(n, args.max_anchors), replace=False))
    snapped, errors = grid.snap(frames["xy"])
    far = f"geo{args.min_geodesic:g}"
    rows, distances = [], []
    overlaps: dict[str, dict[str, list[float]]] = {}
    modes = {"visual": 0.0}
    if "proprio" in frames:
        modes["visual_proprio"] = args.alpha
    costs_by_mode: dict[str, list[np.ndarray]] = {mode: [] for mode in modes}
    for mode in modes:
        overlaps[mode] = {}
    for anchor in anchors:
        eligible = np.flatnonzero(
            (frames["episode"] != frames["episode"][anchor])
            | (np.abs(frames["step"] - frames["step"][anchor]) > 2 * args.frameskip)
        )
        if not len(eligible):
            continue
        pairs = np.column_stack([np.full(len(eligible), anchor), eligible])
        field = grid.distances(snapped[anchor])
        # Subset thresholds are in maze cells, so the same values mean the same
        # layout distance at any maze_scale.
        geo = field[tuple(snapped[eligible].T)] / grid.maze_scale
        euclidean = (
            np.linalg.norm(frames["xy"][eligible] - frames["xy"][anchor], axis=1) / grid.maze_scale
        )
        sampled = rng.choice(
            len(eligible), min(len(eligible), args.goals_per_anchor), replace=False
        )
        rows.append(pairs[sampled])
        distances.append(np.column_stack([geo[sampled], euclidean[sampled]]))
        for mode, alpha in modes.items():
            costs = geometry.pair_costs(
                geometry.build_objective(alpha),
                frames["visual"],
                pairs,
                frames.get("proprio") if alpha else None,
            )
            costs_by_mode[mode].append(costs[sampled])
            for label, mask in (
                ("random", np.isfinite(geo)),
                (far, np.isfinite(geo) & (geo >= args.min_geodesic)),
            ):
                candidates = np.flatnonzero(mask)
                latent_order = candidates[np.argsort(costs[candidates], kind="stable")]
                xy_order = candidates[np.argsort(euclidean[candidates], kind="stable")]
                for k in (5, 10, 20):
                    key = f"{label}_{k}"
                    overlaps[mode].setdefault(key, [])
                    if len(candidates) >= k:
                        overlaps[mode][key].append(
                            len(np.intersect1d(latent_order[:k], xy_order[:k])) / k
                        )
    if not rows:
        raise ValueError("no eligible anchor-goal pairs")
    pairs = np.concatenate(rows)
    geo, euclidean = np.concatenate(distances).T
    results = {}
    for mode in modes:
        costs = np.concatenate(costs_by_mode[mode])
        blocks = {}
        for label, mask in (("random", np.ones(len(geo), bool)), (far, geo >= args.min_geodesic)):
            blocks[label] = pair_metrics(costs[mask], geo[mask], euclidean[mask], pairs[mask])
            blocks[label]["knn_xy_overlap"] = {
                str(k): dict(
                    overlap=geometry.mean_defined(overlaps[mode][f"{label}_{k}"]),
                    n_anchors=len(overlaps[mode][f"{label}_{k}"]),
                )
                for k in (5, 10, 20)
            }
        results[mode] = dict(
            alpha=modes[mode],
            **blocks,
            wall_crossing=wall_crossing(
                costs, geo, euclidean, args.wall_max_euclidean, args.wall_min_geodesic
            ),
        )
    position = xy_readout(frames, args)
    heading = heading_readout(frames, args)
    return dict(
        n_frames=n,
        n_anchors=len(anchors),
        snap_error_max=float(errors.max()),
        snap_error_mean=float(errors.mean()),
        costs=results,
        xy_readout=position,
        heading_readout=heading,
        position_heading_variance=dict(
            xy_fraction=position.get("latent_variance_fraction"),
            heading_fraction=heading.get("latent_variance_fraction"),
            convention="held-out centered latent variance projected onto each ridge column space; "
            "subspaces may overlap, fractions need not sum to one",
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout", default=None, help="Maze layout (e.g. u_maze, medium); overrides the run config"
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--valid-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--proprio-stats",
        type=Path,
        help="Saved training statistics NPZ: proprio_mean, proprio_std",
    )
    for name, default in (
        ("seed", 0),
        ("max-episodes", 32),
        ("frames-per-episode", 256),
        ("max-anchors", 128),
        ("goals-per-anchor", 128),
        ("chunk-size", 64),
        ("readout-frames", 2048),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--grid-resolution", type=float, default=0.1)
    parser.add_argument("--maze-scale", type=float)
    parser.add_argument("--coordinate-offset", type=float, default=-0.2)
    parser.add_argument("--agent-radius", type=float)
    parser.add_argument("--readout-alpha", type=float, default=1.0)
    parser.add_argument(
        "--min-geodesic", type=float, default=3.0, help="Far-pair block threshold, in maze cells"
    )
    parser.add_argument(
        "--wall-max-euclidean",
        type=float,
        default=1.0,
        help="Wall-crossing maximum Euclidean distance, in maze cells",
    )
    parser.add_argument(
        "--wall-min-geodesic",
        type=float,
        default=2.0,
        help="Wall-crossing minimum geodesic distance, in maze cells",
    )
    args = parser.parse_args(argv)
    for key in (
        "max_episodes",
        "frames_per_episode",
        "max_anchors",
        "goals_per_anchor",
        "chunk_size",
        "readout_frames",
    ):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.alpha <= 0 or args.readout_alpha < 0 or args.grid_resolution <= 0:
        parser.error("alpha and resolution must be positive; ridge alpha must be nonnegative")
    thresholds = (args.min_geodesic, args.wall_max_euclidean, args.wall_min_geodesic)
    if not (np.isfinite(thresholds).all() and min(thresholds) >= 0 and args.min_geodesic > 0):
        parser.error("subset thresholds must be finite and nonnegative; --min-geodesic positive")
    checkpoint = args.checkpoint or args.run / "checkpoints/model_latest.pt"
    cfg, transform, model, _ = geometry.load_latent_model(args.run, checkpoint, args.device)
    layout, maze = resolve_layout(cfg, getattr(args, "layout", None))
    kwargs = cfg.get("env", {}).get("kwargs", {})
    # Missing radius preserves the historical point-grid probe; explicit None
    # means the environment's legacy physical radius.
    radius = args.agent_radius if args.agent_radius is not None else kwargs.get("agent_radius", 0.0)
    scale = args.maze_scale if args.maze_scale is not None else kwargs.get("maze_scale", 1.0)
    radius = 0.1 if radius is None else float(radius)
    grid = MazeGrid(
        maze,
        args.grid_resolution,
        offset=args.coordinate_offset,
        agent_radius=radius,
        maze_scale=scale,
    )
    frames, sampling = load_frames(cfg, model, transform, args)
    args.frameskip = sampling["frameskip"]
    report = dict(
        schema_version=2,
        run=str(args.run),
        checkpoint=str(checkpoint),
        seed=args.seed,
        layout=layout,
        maze=maze.tolist(),
        sampling=sampling,
        parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        geometry=dict(
            resolution=args.grid_resolution,
            coordinate_offset=args.coordinate_offset,
            maze_scale=scale,
            connectivity=8,
            corner_cutting=False,
            particle_radius=radius,
            erosion="Euclidean sphere-to-wall-box distance",
            temporal_exclusion="+/-2 model steps in the same episode",
            subset_distance_unit="maze cells",
            min_geodesic=args.min_geodesic,
            wall_max_euclidean=args.wall_max_euclidean,
            wall_min_geodesic=args.wall_min_geodesic,
        ),
        results=analyze(frames, grid, args),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

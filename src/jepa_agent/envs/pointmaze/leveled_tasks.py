"""Sample, render and summarise the point-maze leveled evaluation tasks.

A level is a band of geodesic start-to-goal distance (the shortest path
around the walls, in maze cells) over the env's own random start and goal
distribution: uniform over the free space, 0.1 maze units from the walls, at
rest unless ``--task-velocity random``. ``sample`` draws tasks seed by seed
from that distribution, keeps the ones inside the band whose start and goal
both lie at least
``--min-train-dist`` from every training-data state, times a scripted
controller to each goal and writes a ``task_spec.npz``
that ``task_source=file`` loads, plus per-seed 50-task files and a
``tasks.json`` with one row per task. ``examples`` renders a few tasks per
level with the geodesic drawn on the env's own frame, ``maps`` draws the test
draws' starts and goals on each maze, and ``stats`` prints the table in
``docs/envs/pointmaze.md``.

    python -m jepa_agent.envs.pointmaze.leveled_tasks sample point_maze_medium \\
        --out tasks --dsets $DATASET_DIR easy=2:3.5:3000000 medium=3.5:5:4000000 hard=5:inf:2000000
    python -m jepa_agent.envs.pointmaze.leveled_tasks examples tasks docs/assets/pointmaze
    python -m jepa_agent.envs.pointmaze.leveled_tasks maps tasks docs/assets/pointmaze
    python -m jepa_agent.envs.pointmaze.leveled_tasks stats tasks

``--dsets`` is the datasets root (``$DATASET_DIR``, one folder per env as
``ja data fetch`` lays them out); the overlap check reads every table under
``<env>/<split>/data/``. Rendering needs a GL backend
(``MUJOCO_GL=egl`` on a GPU node).
"""

# Copyright (c) 2026 Agentic Learning AI Lab, New York University (MIT; see LICENSE).

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import time
from pathlib import Path

import numpy as np

from jepa_agent.hub import ORG

MAZES = {
    "point_maze": ("u_maze", "umaze"),
    "point_maze_medium": ("medium", "medmaze"),
}
"""env name -> (maze preset, its training data's folder in the Hub dataset
``<ORG>/ja-benchmark``). The training data is read from
``<--dsets>/<env name>``, the layout ``ja data fetch`` and the dataset configs use."""
EVAL_SEEDS = (100, 101, 102, 42, 43)
"""Test seeds 100-102 take rows 0-149 of a level; validation seeds 42-43 rows 150-249."""
GOAL_H = 25
"""Written into every file; a run's ``goal_H`` replaces it (``task_source=file``)."""


def level_dirs(env_dir: Path) -> list[Path]:
    """A maze's level folders, shortest band first. The order comes from each
    level's ``geodesic_range`` in ``tasks.json``, not from its name, so a task set
    under other level names (revisions up to 7ec6f3f call Medium's upper levels
    ``hard`` and ``long``) is reported in full."""
    if not env_dir.is_dir():
        return []
    found = []
    for d in env_dir.iterdir():
        f = d / "tasks.json"
        if f.exists():
            found.append((json.loads(f.read_text())["geodesic_range"][0], d))
    return [d for _, d in sorted(found, key=lambda x: (x[0], x[1].name))]


# -- geodesic path and a scripted controller ------------------------------------


def geodesic_path(env, a, b):
    """The corners of the shortest route from a to b, from the env's corner graph."""
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    if env._visible(a, b):
        return [a, b]
    corners, _ = env._corner_graph
    nodes = [a, *corners, b]
    n = len(nodes)
    dist = [np.inf] * n
    prev = [-1] * n
    dist[0] = 0.0
    queue = [(0.0, 0)]
    while queue:
        d, i = heapq.heappop(queue)
        if d > dist[i]:
            continue
        if i == n - 1:
            break
        for j in range(n):
            if j == i or not env._visible(nodes[i], nodes[j]):
                continue
            nd = d + float(np.linalg.norm(nodes[i] - nodes[j]))
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                heapq.heappush(queue, (nd, j))
    seq, i = [], n - 1
    while i != -1:
        seq.append(nodes[i])
        i = prev[i]
    return seq[::-1]


def steps_to_goal(raw, path, start, goal, success_dist, max_steps=400):
    """Env steps a scripted controller needs: full speed toward the next corner,
    braking into the goal. None when it does not reach the goal in max_steps."""
    raw.set_init_state(start)
    raw.reset()
    waypoints = [np.asarray(p) for p in path[1:]]
    k = 0
    for t in range(1, max_steps + 1):
        pos, vel = raw.data.qpos[:2].copy(), raw.data.qvel[:2].copy()
        while k < len(waypoints) - 1 and np.linalg.norm(waypoints[k] - pos) < 0.15:
            k += 1
        d = waypoints[k] - pos
        dn = np.linalg.norm(d)
        v_des = 5.0 * d / max(dn, 1e-9)
        if k == len(waypoints) - 1 and dn < 0.6:
            v_des = d / 0.1
        raw.step(np.clip(v_des - vel, -1, 1))
        if np.linalg.norm(raw.data.qpos[:2] - goal[:2]) < success_dist:
            return t
    return None


# -- sample -----------------------------------------------------------------------


def load_states(dsets: Path, env_name: str) -> np.ndarray:
    """Every recorded state of the train and val splits under ``<dsets>/<env_name>``."""
    import pyarrow.parquet as pq

    files = [
        f
        for split in ("train", "val")
        for f in sorted((dsets / env_name / split).glob("data/*/*.parquet"))
    ]
    if not files:
        raise FileNotFoundError(f"no LeRobot tables under {dsets / env_name}/{{train,val}}/data")
    tables = [pq.read_table(f) for f in files]
    return np.concatenate(
        [np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)) for t in tables]
    )


def sample(args: argparse.Namespace) -> None:
    from scipy.spatial import cKDTree

    from jepa_agent.agents.base import ObsGoal
    from jepa_agent.envs.pointmaze.env import MAZE_SPECS, PointMazeEnv
    from jepa_agent.envs.pointmaze.wrapper import SUCCESS_DIST, PointMazeAgentEnv
    from jepa_agent.planning.tasks import TaskSpec

    maze, folder = MAZES[args.env]
    env = PointMazeAgentEnv(maze=maze, task_velocity=args.task_velocity)
    render_env = PointMazeAgentEnv(maze=maze)
    raw = PointMazeEnv(maze_spec=MAZE_SPECS[maze])
    train = load_states(args.dsets, args.env)
    tree_xy, tree_full = cKDTree(train[:, :2]), cKDTree(train)
    for level_arg in args.levels:
        level, band = level_arg.split("=")
        lo_s, hi_s, seed_s = band.split(":")
        lo, hi, seed = float(lo_s), float(hi_s), int(seed_s)
        seed_base = seed
        t0 = time.time()
        rows: list[dict] = []
        starts, goals, draws, rejected = [], [], 0, 0
        while len(rows) < args.n:
            if draws >= args.max_draws:
                raise ValueError(
                    f"{level}: {len(rows)} of {args.n} tasks after {draws} draws "
                    f"({rejected} in band but near the training data); widen the band "
                    "or raise --max-draws"
                )
            s = env.sample_random_start_state(seed)
            g = env.sample_random_goal_state(seed, s)
            draws += 1
            m = env.measure(s, g)
            gd = float(m["goal_distance"])
            if (
                lo <= gd < hi
                and min(tree_full.query(s)[0], tree_full.query(g)[0]) < args.min_train_dist
            ):
                rejected += 1
            elif lo <= gd < hi:
                path = geodesic_path(env, s, g)
                rows.append(
                    {
                        "seed": seed,
                        "geodesic": round(gd, 3),
                        "straight": round(float(m["straight_distance"]), 3),
                        "bends": len(path) - 2,
                        "scripted_steps": steps_to_goal(raw, path, s, g, SUCCESS_DIST),
                    }
                )
                starts.append(s)
                goals.append(g)
            seed += 1
        state_0, state_g = np.array(starts), np.array(goals)
        d_xy0, _ = tree_xy.query(state_0[:, :2])
        d_xyg, _ = tree_xy.query(state_g[:, :2])
        d_f0, _ = tree_full.query(state_0)
        d_fg, _ = tree_full.query(state_g)
        for row, a, b, c, d in zip(rows, d_xy0, d_xyg, d_f0, d_fg, strict=True):
            row.update(
                nn_xy_start=round(float(a), 4),
                nn_xy_goal=round(float(b), 4),
                nn_state_start=round(float(c), 4),
                nn_state_goal=round(float(d), 4),
            )
        # goal frames as the benchmark shows them: the env's reset at the goal state
        frames, proprios = [], []
        for g in state_g:
            obs, _ = render_env.reset(0, g)
            frames.append(obs["visual"])
            proprios.append(obs["proprio"])
        goal = ObsGoal(
            {"visual": np.stack(frames)[:, None], "proprio": np.stack(proprios)[:, None]}
        )
        out = args.out / args.env / level
        (out / "seeds").mkdir(parents=True, exist_ok=True)
        spec = TaskSpec(
            env_name=args.env,
            state_0=state_0,
            state_g=state_g,
            params=[{}] * args.n,
            goal=goal,
            goal_H=GOAL_H,
            gt_actions=None,
        )
        spec.save(out / "task_spec.npz")
        for k, eval_seed in enumerate(EVAL_SEEDS):
            sl = slice(50 * k, 50 * (k + 1))
            if len(state_0[sl]) < 50:
                break  # per-seed files are full 50-task draws; a smaller --n has none
            TaskSpec(
                env_name=args.env,
                state_0=state_0[sl],
                state_g=state_g[sl],
                params=[{}] * 50,
                goal=ObsGoal({key: val[sl] for key, val in goal.obs.items()}),
                goal_H=GOAL_H,
                gt_actions=None,
            ).save(out / "seeds" / f"task_spec_s{eval_seed}.npz")
        sha = hashlib.sha256((out / "task_spec.npz").read_bytes()).hexdigest()
        meta = {
            "env_name": args.env,
            "maze": maze,
            "level": level,
            "geodesic_range": [lo, None if np.isinf(hi) else hi],
            "n": args.n,
            "seed_base": seed_base,
            "last_seed": seed - 1,
            "draws": draws,
            "min_train_dist": args.min_train_dist,
            "rejected_near_training_data": rejected,
            "goal_H": GOAL_H,
            "sampler": "PointMazeAgentEnv.sample_random_start_state / sample_random_goal_state",
            "task_velocity": args.task_velocity,
            "training_data": f"hf://{ORG}/ja-benchmark/{folder} train+val ({len(train)} states)",
            "sha256": sha,
            "tasks": rows,
        }
        (out / "tasks.json").write_text(json.dumps(meta, indent=1))
        steps = np.array([r["scripted_steps"] or np.nan for r in rows])
        print(
            f"{args.env}/{level} [{lo}, {hi}): {args.n} of {draws} draws, {rejected} in band "
            f"but near the training data; geodesic median "
            f"{np.median([r['geodesic'] for r in rows]):.2f}; controller reached "
            f"{np.mean(~np.isnan(steps)):.0%}, steps median {np.nanmedian(steps):.0f}; "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


# -- examples ---------------------------------------------------------------------


def _pixel_map(env, maze: str):
    """Fit qpos -> pixel from the particle's rendered position at three free cells."""
    probes = {
        "u_maze": [(0.8, 0.8), (2.8, 2.8), (0.8, 2.8)],
        "medium": [(0.8, 0.8), (2.8, 2.8), (5.8, 4.8), (0.8, 5.8)],
    }[maze]
    pts, pix = [], []
    for q in probes:
        obs, _ = env.reset(0, np.array([*q, 0.0, 0.0]))
        im = obs["visual"].astype(int)
        mask = (im[..., 1] > im[..., 0] + 40) & (im[..., 1] > im[..., 2] + 40)
        ys, xs = np.nonzero(mask)
        pts.append(q)
        pix.append((xs.mean(), ys.mean()))
    q_xy, px_xy = np.array(pts), np.array(pix)
    ax, bx = np.polyfit(q_xy[:, 0], px_xy[:, 0], 1)
    ay, by = np.polyfit(q_xy[:, 1], px_xy[:, 1], 1)
    return lambda q: (ax * q[0] + bx, ay * q[1] + by)


def examples(args: argparse.Namespace) -> None:
    from PIL import Image, ImageDraw

    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv
    from jepa_agent.planning.tasks import TaskSpec

    args.out.mkdir(parents=True, exist_ok=True)
    for env_name, (maze, _) in MAZES.items():
        env = PointMazeAgentEnv(maze=maze)
        marked = PointMazeAgentEnv(maze=maze, with_target=True)
        to_px = _pixel_map(env, maze)
        for d in level_dirs(args.tasks / env_name):
            level = d.name
            meta = json.loads((d / "tasks.json").read_text())
            spec = TaskSpec.load(d / "task_spec.npz", env_name)
            assert spec.state_g is not None, f"{d}: task_spec.npz has no state_g"
            order = np.argsort([t["geodesic"] for t in meta["tasks"]])
            picks = [
                order[int(q * (len(order) - 1))] for q in np.linspace(0.1, 0.9, args.per_level)
            ]
            for k, i in enumerate(picks):
                start, goal = spec.state_0[i], spec.state_g[i]
                obs, _ = marked.reset(0, np.concatenate([start[:4], goal[:2]]))
                im = Image.fromarray(obs["visual"])  # the env's own 224 px frame
                draw = ImageDraw.Draw(im)
                pts = [tuple(to_px(p)) for p in geodesic_path(env, start, goal)]
                draw.line(pts, fill=(255, 235, 59), width=2)
                for p in pts[1:-1]:
                    draw.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(255, 235, 59))
                name = f"{env_name}_{level}_{k}.png"
                im.save(args.out / name, optimize=True)
                row = meta["tasks"][i]
                print(
                    f"{name}: geodesic {row['geodesic']:.2f} straight {row['straight']:.2f} "
                    f"bends {row['bends']} seed {row['seed']}"
                )


# -- maps -------------------------------------------------------------------------


def maps(args: argparse.Namespace) -> None:
    """One image per level: the maze grid with the test draws' starts and goals."""
    from PIL import Image, ImageDraw

    from jepa_agent.envs.pointmaze.env import MAZE_SPECS, WALL, parse_maze
    from jepa_agent.envs.pointmaze.wrapper import QPOS_CELL_OFFSET
    from jepa_agent.planning.tasks import TaskSpec

    args.out.mkdir(parents=True, exist_ok=True)
    sc, n_test = 32, 150  # pixels per cell; rows 0-149 are the three test draws
    for env_name, (maze, _) in MAZES.items():
        arr = parse_maze(MAZE_SPECS[maze])
        for d in level_dirs(args.tasks / env_name):
            level = d.name
            spec = TaskSpec.load(d / "task_spec.npz", env_name)
            assert spec.state_g is not None, f"{d}: task_spec.npz has no state_g"
            im = Image.new("RGB", (arr.shape[0] * sc, arr.shape[1] * sc), (43, 52, 68))
            draw = ImageDraw.Draw(im)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if arr[i, j] != WALL:
                        draw.rectangle(
                            [i * sc, j * sc, (i + 1) * sc - 1, (j + 1) * sc - 1],
                            fill=(233, 217, 189),
                        )
            for states, color in (
                (spec.state_0[:n_test], (0, 131, 0)),
                (spec.state_g[:n_test], (227, 73, 72)),
            ):
                for q in states:
                    x, y = (
                        (q[0] + QPOS_CELL_OFFSET + 0.5) * sc,
                        (q[1] + QPOS_CELL_OFFSET + 0.5) * sc,
                    )
                    draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color)
            im.save(args.out / f"{env_name}_{level}_tasks.png", optimize=True)
            print(f"{env_name}_{level}_tasks.png: {n_test} starts and goals")


# -- stats ------------------------------------------------------------------------


def stats(args: argparse.Namespace) -> None:
    print(
        "| maze | level | geodesic (cells) | share of random pairs | median geodesic "
        "| mean bends | controller reached | scripted steps (median) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for env_name in MAZES:
        for d in level_dirs(args.tasks / env_name):
            level = d.name
            meta = json.loads((d / "tasks.json").read_text())
            rows = meta["tasks"]
            lo, hi = meta["geodesic_range"]
            band = f"{lo:g} to {hi:g}" if hi else f"{lo:g} and up"
            geodesic = np.median([r["geodesic"] for r in rows])
            bends = np.mean([r["bends"] for r in rows])
            steps = np.array([r["scripted_steps"] or np.nan for r in rows])
            in_band = meta["n"] + meta.get("rejected_near_training_data", 0)
            share = 100 * in_band / meta["draws"]
            print(
                f"| {env_name} | {level} | {band} | {share:.0f}% | {geodesic:.1f} "
                f"| {bends:.1f} | {np.mean(~np.isnan(steps)):.0%} | {np.nanmedian(steps):.0f} |"
            )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="draw the levels of one env")
    p.add_argument("env", choices=sorted(MAZES))
    p.add_argument("levels", nargs="+", help="<level>=<lo>:<hi>:<seed base>; hi may be inf")
    p.add_argument("--out", type=Path, required=True, help="tasks root (one folder per env)")
    p.add_argument("--dsets", type=Path, required=True, help="folder of LeRobot datasets")
    p.add_argument("--n", type=int, default=500, help="tasks per level (default 500)")
    p.add_argument(
        "--task-velocity",
        choices=["zero", "random"],
        default="zero",
        help="start and goal velocities: at rest (default) or uniform over the state ranges",
    )
    p.add_argument(
        "--max-draws",
        type=int,
        default=200_000,
        help="give up on a level after this many draws (default 200000)",
    )
    p.add_argument(
        "--min-train-dist",
        type=float,
        default=0.02,
        help="reject a draw whose start or goal lies within this distance (position and "
        "velocity, maze units) of a training-data state; default 0.02",
    )
    p.set_defaults(func=sample)
    p = sub.add_parser("examples", help="render a few tasks per level")
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-level", type=int, default=3)
    p.set_defaults(func=examples)
    p = sub.add_parser("maps", help="draw the test draws' starts and goals on each maze")
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(func=maps)
    p = sub.add_parser("stats", help="print the per-level table")
    p.add_argument("tasks", type=Path)
    p.set_defaults(func=stats)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

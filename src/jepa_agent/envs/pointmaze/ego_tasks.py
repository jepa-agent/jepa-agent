"""Convert top-down point-maze task files into first-person ones.

The first-person maze is the same layout at two units per cell, so each
top-down start and goal position is doubled. A position closer to a wall than
the first-person sampler allows (0.10 clearance for the 0.25-radius agent) is
pushed straight out to that clearance. Start and goal headings are uniform
draws from a generator seeded by the env, ``--level`` and ``--seed``, and every
state is at rest. The goal frames are rendered in the first-person env at the
goal pose.

    python -m jepa_agent.envs.pointmaze.ego_tasks point_maze_ego \\
        tasks/point_maze/hard/seeds/task_spec_s42.npz \\
        tasks/point_maze_ego/hard/seeds/task_spec_s42.npz --level hard --seed 42

The input is a file that ``jepa_agent.envs.pointmaze.leveled_tasks sample``
wrote, and the output loads with ``task_source=file``. Rendering needs a GL
backend (``MUJOCO_GL=egl`` on a GPU node).
"""

# Copyright (c) 2026 Agentic Learning AI Lab, New York University (MIT; see LICENSE).

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np

EGO_ENVS = {"point_maze_ego": "point_maze", "point_maze_medium_ego": "point_maze_medium"}
"""first-person env config -> the top-down env its tasks are converted from."""
CLEARANCE = 0.10
GOAL_H = 25
"""Written into every file; a run's ``goal_H`` replaces it (``task_source=file``)."""


def push_clear(geometry, xy) -> np.ndarray:
    """Move ``xy`` straight away from the nearest wall until it has the clearance."""
    xy = np.array(xy, dtype=np.float64)
    for _ in range(200):
        if geometry.clearance(xy) >= CLEARANCE:
            return xy
        offset = xy - geometry.walls
        delta = np.sign(offset) * np.maximum(np.abs(offset) - geometry.scale / 2, 0)
        nearest = delta[np.argmin(np.linalg.norm(delta, axis=1))]
        xy = xy + 0.01 * nearest / max(np.linalg.norm(nearest), 1e-9)
    raise ValueError(f"could not move {xy} clear of the walls")


def ego_states(geometry, top_states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """First-person states (x, y, vx, vy, heading, cos, sin) for top-down states."""
    out = []
    for xy in top_states[:, :2]:
        moved = push_clear(geometry, 2 * xy)
        heading = rng.uniform(-np.pi, np.pi)
        out.append(np.r_[moved, 0.0, 0.0, heading, np.cos(heading), np.sin(heading)])
    return np.stack(out)


def convert(env_config: str, source: Path, out: Path, level: str, seed: int) -> None:
    from typing import Any, cast

    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    from jepa_agent.envs.registration import make_env
    from jepa_agent.planning.tasks import ObsGoal, TaskSpec

    with initialize_config_module("jepa_agent.configs", version_base=None):
        cfg = compose("base/plan", overrides=[f"env={env_config}"])
    kwargs = cast(dict[str, Any], OmegaConf.to_container(cfg.env.kwargs, resolve=True))
    env: Any = make_env(cfg.env.name, **kwargs)
    geometry = env.env.geometry
    top = TaskSpec.load(source, EGO_ENVS[env_config])
    rng = np.random.default_rng([zlib.crc32(f"{env_config}/{level}".encode()), seed])
    if top.state_g is None:
        raise ValueError(f"{source} has no goal states")
    starts = ego_states(geometry, top.state_0, rng)
    goals = ego_states(geometry, top.state_g, rng)
    frames = []
    for goal in goals:
        obs, _ = env.reset(seed, goal)
        frames.append({key: np.asarray(value) for key, value in obs.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    TaskSpec(
        env_name=cfg.env.name,
        state_0=starts,
        params=[{} for _ in starts],
        state_g=goals,
        goal=ObsGoal({key: np.stack([f[key] for f in frames])[:, None] for key in frames[0]}),
        goal_H=GOAL_H,
        gt_actions=None,
    ).save(out)
    env.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("env", choices=sorted(EGO_ENVS), help="first-person env config")
    parser.add_argument("source", type=Path, help="top-down task file")
    parser.add_argument("out", type=Path, help="first-person task file to write")
    parser.add_argument("--level", required=True, help="level name, part of the heading seed")
    parser.add_argument("--seed", type=int, required=True, help="task seed of the source file")
    args = parser.parse_args(argv)
    convert(args.env, args.source, args.out, args.level, args.seed)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Sample the leveled evaluation tasks of DM Control Reacher.

A task is a start and a goal arm pose, both at rest. The shoulder angle is
uniform over the circle and the wrist angle uniform over its joint range. A
level is a band of joint distance between the two poses, in radians, with the
shoulder taken the short way round. Each task seed gets its own file of
``--n`` tasks per level, drawn from a generator seeded with ``1000 + seed``:

    python -m jepa_agent.envs.dmc.reacher_tasks --out tasks/reacher --seeds 42 43

writes ``<out>/<level>/seeds/task_spec_s<seed>.npz`` for the levels ``easy``,
``medium`` and ``hard``, in the format ``task_source=file`` loads. The goal
frames are rendered by the env, so this needs a GL backend (``MUJOCO_GL=egl``
on a GPU node) and the render settings the model was trained with.
"""

# Copyright (c) 2026 Agentic Learning AI Lab, New York University (MIT; see LICENSE).

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

LEVELS = {"easy": (0.5, 1.5), "medium": (1.5, 3.0), "hard": (3.0, 9.0)}
"""level -> [lo, hi) band of joint distance in radians."""
GOAL_H = 25
"""Written into every file; a run's ``goal_H`` replaces it (``task_source=file``)."""


def joint_distance(start: np.ndarray, goal: np.ndarray) -> float:
    """Distance between two poses in joint space, the shoulder the short way round."""
    shoulder = (goal[0] - start[0] + np.pi) % (2 * np.pi) - np.pi
    return float(np.linalg.norm([shoulder, goal[1] - start[1]]))


def draw_levels(
    rng: np.random.Generator, wrist_low: float, wrist_high: float, n: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Draw pose pairs until every level holds ``n``; returns level -> (starts, goals)."""
    got: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {level: [] for level in LEVELS}
    while any(len(pairs) < n for pairs in got.values()):
        start, goal = (
            np.array([rng.uniform(-np.pi, np.pi), rng.uniform(wrist_low, wrist_high), 0, 0])
            for _ in range(2)
        )
        distance = joint_distance(start, goal)
        for level, (lo, hi) in LEVELS.items():
            if lo <= distance < hi and len(got[level]) < n:
                got[level].append((start, goal))
    return {
        level: (np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]))
        for level, pairs in got.items()
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="tasks root (one folder per level)")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="task seeds")
    parser.add_argument("--n", type=int, default=50, help="tasks per level and seed (default 50)")
    parser.add_argument("--render-size", type=int, default=224)
    parser.add_argument(
        "--floor-texture-anchor", default="center", choices=["native", "corner", "center"]
    )
    args = parser.parse_args(argv)

    from typing import Any

    from jepa_agent.envs.registration import make_env
    from jepa_agent.planning.tasks import ObsGoal, TaskSpec

    env: Any = make_env(
        "dmc_reacher_hard",
        render_size=args.render_size,
        floor_texture_anchor=args.floor_texture_anchor,
    )
    env.reset(seed=0, state=np.zeros(4))
    wrist_low, wrist_high = env.env.physics.model.jnt_range[env._wrist_joint_id]
    for seed in args.seeds:
        levels = draw_levels(np.random.default_rng(1000 + seed), wrist_low, wrist_high, args.n)
        for level, (starts, goals) in levels.items():
            frames = np.stack([env.reset(seed=0, state=g)[0]["visual"] for g in goals])[:, None]
            out = args.out / level / "seeds"
            out.mkdir(parents=True, exist_ok=True)
            TaskSpec(
                env_name="dmc_reacher_hard",
                state_0=starts,
                params=[{} for _ in starts],
                state_g=goals,
                goal=ObsGoal({"visual": frames, "proprio": goals.astype(np.float32)[:, None]}),
                goal_H=GOAL_H,
                gt_actions=None,
            ).save(out / f"task_spec_s{seed}.npz")
        print(f"seed {seed}: {args.n} tasks per level under {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()

"""Sample random evaluation tasks for DM Control Reacher.

A task is a start and a goal arm pose, both at rest and drawn independently.
The shoulder angle is uniform over the circle and the wrist angle uniform over
its joint range. A pair is redrawn when its start already counts as a success,
so no task is solved before the first action. Each task seed gets its own file
of ``--n`` tasks, drawn from a generator seeded with ``2000 + seed``:

    python -m jepa_agent.envs.dmc.reacher_tasks --out tasks/reacher --seeds 42 43

writes ``<out>/task_spec_s<seed>.npz`` in the format ``task_source=file`` loads.
The goal frames are rendered by the env, so this needs a GL backend
(``MUJOCO_GL=egl`` on a GPU node) and the render settings the model was
trained with.
"""

# Copyright (c) 2026 Agentic Learning AI Lab, New York University (MIT; see LICENSE).

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

GOAL_H = 25
"""Written into every file; a run's ``goal_H`` replaces it (``task_source=file``)."""
LINK_LENGTH = 0.12
"""Length of each of the two arm links, in metres."""


def fingertip(pose: np.ndarray) -> np.ndarray:
    """Planar fingertip position of a pose (shoulder, wrist, ...)."""
    a, b = pose[0], pose[0] + pose[1]
    return LINK_LENGTH * np.array([np.cos(a) + np.cos(b), np.sin(a) + np.sin(b)])


def solved_at_start(start: np.ndarray, goal: np.ndarray) -> bool:
    """Whether the start already meets a success rule: each joint within 0.05 rad,
    or joints within 0.2 rad and the fingertip within 0.05 m."""
    shoulder = (goal[0] - start[0] + np.pi) % (2 * np.pi) - np.pi
    delta = np.array([shoulder, goal[1] - start[1]])
    close_tip = float(np.linalg.norm(fingertip(goal) - fingertip(start))) < 0.05
    return bool(np.all(np.abs(delta) < 0.05) or (np.linalg.norm(delta) < 0.2 and close_tip))


def draw_pairs(
    rng: np.random.Generator, wrist_low: float, wrist_high: float, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n`` (start, goal) pose pairs, skipping the ones solved at the start."""
    starts: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    while len(starts) < n:
        start, goal = (
            np.array([rng.uniform(-np.pi, np.pi), rng.uniform(wrist_low, wrist_high), 0, 0])
            for _ in range(2)
        )
        if solved_at_start(start, goal):
            continue
        starts.append(start)
        goals.append(goal)
    return np.stack(starts), np.stack(goals)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for the task files")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="task seeds")
    parser.add_argument("--n", type=int, default=50, help="tasks per seed (default 50)")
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
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        starts, goals = draw_pairs(
            np.random.default_rng(2000 + seed), wrist_low, wrist_high, args.n
        )
        frames = np.stack([env.reset(seed=0, state=g)[0]["visual"] for g in goals])[:, None]
        TaskSpec(
            env_name="dmc_reacher_hard",
            state_0=starts,
            params=[{} for _ in starts],
            state_g=goals,
            goal=ObsGoal({"visual": frames, "proprio": goals.astype(np.float32)[:, None]}),
            goal_H=GOAL_H,
            gt_actions=None,
        ).save(args.out / f"task_spec_s{seed}.npz")
        print(f"seed {seed}: {args.n} tasks in {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()

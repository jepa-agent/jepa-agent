"""Collect random-policy trajectories from a DM Control environment.

Supported tasks: ``dmc_reacher_hard``, ``dmc_cartpole_swingup``, and
``dmc_ball_in_cup_catch``. Episodes are collected into a raw staging folder
beside the output, then converted (``jepa_agent.data.lerobot``, frames kind) into
a LeRobot v3.0 collection with ``train/`` and ``val/`` datasets, which
``jepa_agent.data.envs.dmc`` reads; the staging folder is removed after.

Example::

    MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
      python -m jepa_agent.data.envs.dmc.collect --env dmc_reacher_hard \
      --output "$DATASET_DIR/dmc_reacher_hard" \
      --episodes 3000 --steps 100 --workers 8

The output directory must not already exist; it is written only once every
episode is collected, so an interrupted collection never looks finished.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.envs.dmc.loader import FORMAT
from jepa_agent.data.lerobot import collection_out, convert_staged, recover_replaced, staging_path
from jepa_agent.envs.dmc.spec import TASK_SPECS, get_task_spec
from jepa_agent.hub import lock_beside


@dataclass(frozen=True)
class CollectConfig:
    env_name: str
    render_size: int
    action_repeat: int
    render_backend: str
    output: str


def _make_env(cfg: CollectConfig) -> Any:
    os.environ.setdefault("MUJOCO_GL", cfg.render_backend)
    if cfg.render_backend in {"egl", "osmesa"}:
        os.environ.setdefault("PYOPENGL_PLATFORM", cfg.render_backend)

    from jepa_agent.envs.registration import make_env

    return make_env(
        cfg.env_name,
        render_size=cfg.render_size,
        action_repeat=cfg.action_repeat,
    )


def _collect_episode(
    env: Any, output: Path, job: tuple[int, int, int]
) -> tuple[int, np.ndarray, np.ndarray]:
    episode, seed, steps = job
    init_state = env.sample_random_start_state(seed)
    obs, state = env.reset(seed=seed, state=init_state)
    rng = np.random.RandomState(seed + 1)

    frames = np.empty((steps, env.render_size, env.render_size, 3), dtype=np.uint8)
    # MuJoCo integrates in float64. Keep its state lossless so any stored row
    # can restart the original trajectory exactly; proprio is downcast by the
    # loader at the model boundary.
    states = np.empty((steps, env.state_dim), dtype=np.float64)
    actions = np.empty((steps, env.action_dim), dtype=np.float32)
    for t in range(steps):
        action = rng.uniform(env.action_low, env.action_high).astype(np.float32)
        frames[t] = obs["visual"]
        states[t] = state
        actions[t] = action
        next_obs, next_states = env.step(action[None])
        obs = {key: value[0] for key, value in next_obs.items()}
        state = next_states[0]

    path = output / "obses" / f"episode_{episode:06d}.pth"
    temporary = path.with_suffix(".pth.tmp")
    torch.save(torch.from_numpy(frames), temporary)
    temporary.replace(path)
    return episode, states, actions


def _collect_chunk(
    payload: tuple[CollectConfig, list[tuple[int, int, int]]],
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    cfg, jobs = payload
    env = _make_env(cfg)
    try:
        output = Path(cfg.output)
        return [_collect_episode(env, output, job) for job in jobs]
    finally:
        # Close while dm_control's render executor is still alive. Deferring
        # this to process atexit produces noisy context-cleanup failures.
        env.close()


def collect(
    output: Path,
    env_name: str,
    episodes: int,
    steps: int,
    image_size: int,
    action_repeat: int,
    seed: int,
    workers: int,
    render_backend: str,
) -> None:
    if episodes < 2:
        raise ValueError("episodes must be at least 2 so train/validation can both be non-empty")
    if steps < 2:
        raise ValueError("steps must be at least 2")
    if image_size < 1:
        raise ValueError("image_size must be positive")
    if action_repeat < 1:
        raise ValueError("action_repeat must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    spec = get_task_spec(env_name)
    output = collection_out(output)  # resolved first: convert_staged replaces this folder
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_beside(output)
    try:
        recover_replaced(output)
        if output.exists():
            raise FileExistsError(f"{output} exists")
        final, output = output, staging_path(output)
        if output.exists():  # left by an interrupted run
            shutil.rmtree(output)
        output.mkdir(parents=True)
        (output / "obses").mkdir()

        cfg = CollectConfig(
            env_name=env_name,
            render_size=image_size,
            action_repeat=action_repeat,
            render_backend=render_backend,
            output=str(output.resolve()),
        )
        jobs = [(episode, seed + episode, steps) for episode in range(episodes)]
        states = np.empty((episodes, steps, spec.state_dim), dtype=np.float64)
        actions = np.empty((episodes, steps, spec.action_dim), dtype=np.float32)

        collected = 0

        def record(result: tuple[int, np.ndarray, np.ndarray]) -> None:
            nonlocal collected
            episode, episode_states, episode_actions = result
            states[episode] = episode_states
            actions[episode] = episode_actions
            collected += 1
            with (output / "collection_progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"episode": collected, "episodes": episodes}) + "\n")
            print(f"collected episode {collected}/{episodes}", flush=True)

        if workers == 1:
            env = _make_env(cfg)
            try:
                for job in jobs:
                    record(_collect_episode(env, output, job))
            finally:
                env.close()
        else:
            # Reuse one simulator for a modest chunk while still returning progress
            # regularly and ensuring every task closes its render context cleanly.
            chunk_size = max(1, len(jobs) // (workers * 8))
            chunks = [jobs[start : start + chunk_size] for start in range(0, len(jobs), chunk_size)]
            ctx = mp.get_context("spawn")
            with ctx.Pool(min(workers, len(chunks))) as pool:
                for results in pool.imap_unordered(
                    _collect_chunk, [(cfg, chunk) for chunk in chunks]
                ):
                    for result in results:
                        record(result)

        torch.save(torch.from_numpy(states), output / "states.pth")
        torch.save(torch.from_numpy(actions), output / "actions.pth")
        torch.save(torch.full((episodes,), steps, dtype=torch.int64), output / "seq_lengths.pth")
        manifest = {
            "format": FORMAT,
            "created": datetime.now(UTC).isoformat(),
            "env_name": spec.env_name,
            "suite": {"domain": spec.domain, "task": spec.task},
            "versions": {
                "jepa_agent": version("jepa-agent"),
                "dm_control": version("dm-control"),
                "mujoco": version("mujoco"),
            },
            "episodes": episodes,
            "steps_per_episode": steps,
            "state_layout": spec.state_layout,
            "states": {"shape": [spec.state_dim], "dtype": "float64"},
            "goal": spec.goal_contract,
            "frames": {
                "shape": [image_size, image_size, 3],
                "layout": "HWC",
                "dtype": "uint8",
            },
            "conventions": {
                "action": "outgoing",
                "action_boundary": "sampled",
                "control_steps_per_frame": action_repeat,
                "proprio": {"source": "state", "slice": [0, spec.state_dim]},
                "native_target_visible": spec.native_target_visible,
            },
            "collector": {
                "render_size": cfg.render_size,
                "action_repeat": cfg.action_repeat,
                "render_backend": cfg.render_backend,
                "seed": seed,
                "workers": workers,
                "policy": "uniform_random",
            },
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        probe = _make_env(cfg)
        try:  # the frame period: one control step per action repeat
            fps = round(1 / (probe.env.control_timestep() * action_repeat))
        finally:
            probe.close()
        convert_staged(
            output,
            final,
            fps=fps,
            task=f"{spec.domain}/{spec.task}",
            robot_type=spec.env_name,
            source=f"jepa_agent.data.envs.dmc.collect: {spec.env_name}, "
            f"{episodes} uniform-random episodes, seed {seed}",
        )
        print(f"finished {episodes} episodes at {final}")
    finally:
        os.close(lock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        dest="env_name",
        choices=sorted(TASK_SPECS),
        default="dmc_reacher_hard",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=84)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--render-backend",
        choices=("egl", "osmesa", "glfw"),
        default=os.environ.get("MUJOCO_GL", "egl"),
    )
    args = parser.parse_args()
    collect(**vars(args))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train an RL baseline on the batched rope env, with rsl_rl.

    # on-policy
    uv run --extra envs-rope --extra rl python -m jepa_agent.agents.rl_agents.train \
        --algo ppo --num-envs 64 --iterations 500

    # off-policy (FlashSAC, leggedrobotics/rsl_rl PR #227)
    uv run --extra envs-rope --extra rl python -m jepa_agent.agents.rl_agents.train \
        --algo flashsac --num-envs 64 --iterations 500

Environments are worlds inside one Newton model, so ``--num-envs`` is nearly
free up to ~64: 64 worlds run at 0.067 s per push per env against 1.89 s for a
single world (docs/envs/rope.md, "Cost"). That is what makes on-policy RL
affordable here at all, and rsl_rl is built for exactly this shape of env.

rsl_rl owns the run directory: TensorBoard event files, periodic checkpoints
(``model_<iter>.pt``), the resolved config, and git state all land under
``--out/<run>``. Point TensorBoard at ``--out`` to watch a run.

The policy acts on the privileged rope state, so this is an oracle-state upper
bound rather than a like-for-like comparison with a world-model agent reading
224x224 frames (docs/rl-baseline.md).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from jepa_agent.agents.rl_agents.configs import ALGORITHMS
from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask, RopeTaskConfig
from jepa_agent.agents.rl_agents.rsl_env import RopeRslVecEnv
from jepa_agent.envs.rope.vector import RopeVectorAgentEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", default="ppo", choices=sorted(ALGORITHMS))
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=20, help="Pushes per episode.")
    parser.add_argument("--num-steps-per-env", type=int, default=None, help="Default: horizon.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rope-model", default=None)
    parser.add_argument("--success-bonus", type=float, default=1.0)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from.")
    parser.add_argument("--out", type=Path, default=Path("outputs/rope_rl"))
    # rsl_rl's logger drives the dashboard; tensorboard needs no extra flags.
    parser.add_argument(
        "--logger", default="tensorboard", choices=["tensorboard", "wandb", "neptune"]
    )
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument(
        "--video-every",
        type=int,
        default=50,
        help="Record a rollout video every N iterations (0 disables).",
    )
    parser.add_argument("--video-stride", type=int, default=4, help="Capture 1 in N sim frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from rsl_rl.runners import OffPolicyRunner, OnPolicyRunner

    run = args.run_name or f"{args.algo}-{time.strftime('%Y%m%d-%H%M%S')}"
    log_dir = args.out / run
    log_dir.mkdir(parents=True, exist_ok=True)

    overrides = {} if args.rope_model is None else {"rope_model": args.rope_model}
    env = RopeVectorAgentEnv(args.num_envs, render_obs=False, **overrides)
    task = RopeGoalTask(
        env,
        RopeTaskConfig(horizon=args.horizon, success_bonus=args.success_bonus),
        seed=args.seed,
    )
    vec_env = RopeRslVecEnv(task, device=args.device)

    cfg = ALGORITHMS[args.algo](num_steps_per_env=args.num_steps_per_env or args.horizon)
    cfg["seed"] = args.seed
    cfg["logger"] = args.logger
    if args.wandb_project:
        cfg["wandb_project"] = args.wandb_project
    (log_dir / "resolved_config.json").write_text(
        json.dumps({"train": cfg, "env": vec_env.cfg}, indent=2)
    )

    runner_cls = OffPolicyRunner if args.algo == "flashsac" else OnPolicyRunner
    runner = runner_cls(vec_env, cfg, log_dir=str(log_dir), device=args.device)
    if args.resume:
        runner.load(args.resume)

    print(
        f"{args.algo} on rope: {args.num_envs} worlds, horizon {args.horizon}, "
        f"obs {task.obs_dim}, device {args.device}\n"
        f"  logs: {log_dir}\n"
        f"  tensorboard --logdir {args.out}",
        flush=True,
    )
    # rsl_rl owns the training loop and has no per-iteration hook, so videos come
    # from running `learn` in chunks. A scalar curve cannot say *why* a rope
    # policy is stuck — whether it misses the rope, shoves it off the table, or
    # nudges it correctly but too slowly — and one rendered episode can.
    every = args.video_every if args.video_every > 0 else args.iterations
    done_iters = 0
    while done_iters < args.iterations:
        chunk = min(every, args.iterations - done_iters)
        runner.learn(num_learning_iterations=chunk)
        done_iters += chunk
        if args.video_every > 0:
            from jepa_agent.agents.rl_agents.rollout import record_episode

            path = log_dir / "videos" / f"rollout_{done_iters:05d}.mp4"
            try:
                metrics = record_episode(
                    task,
                    runner.get_inference_policy(args.device),
                    path,
                    stride=args.video_stride,
                    device=args.device,
                    to_obs=vec_env.to_obs,
                )
                print(f"  video {path.name}: {metrics}", flush=True)
            except Exception as exc:  # a video is never worth losing a run over
                print(f"  video failed ({exc}); training continues", flush=True)

    print(f"done; diverged episodes: {task.diverged}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

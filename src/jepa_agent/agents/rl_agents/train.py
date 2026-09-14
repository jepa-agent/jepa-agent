#!/usr/bin/env python
"""Train the PPO baseline on the batched rope env.

    uv run --extra envs-rope python -m jepa_agent.agents.rl_agents.train \
        --num-envs 64 --total-steps 200000

Environments are worlds inside one Newton model, so ``--num-envs`` costs almost
nothing up to ~64: 64 worlds run at 0.067 s per push per env against 1.89 s for a
single world (docs/envs/rope.md, "Cost"). This is what makes an on-policy method
affordable here at all.

The policy acts on the privileged rope state, so this is an oracle-state upper
bound rather than a like-for-like comparison with a world-model agent working
from 224x224 frames.

Writes a JSONL log and the final weights under --out (an ignored outputs dir);
nothing large goes near git.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from jepa_agent.agents.rl_agents.ppo import PPOConfig, PPOTrainer
from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask, RopeTaskConfig
from jepa_agent.envs.rope.vector import RopeVectorAgentEnv
from jepa_agent.logging import init_wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--horizon", type=int, default=20, help="Pushes per episode.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rope-model", default=None)
    parser.add_argument("--success-bonus", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/rope_ppo"), help="Run directory.")
    # Dashboard is opt-in and configured here, never hardcoded: the same
    # `wandb.*` keys the rest of the repo uses, defaulting to disabled.
    parser.add_argument(
        "--wandb-mode", default="disabled", choices=["disabled", "online", "offline"]
    )
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_log.jsonl"

    overrides = {} if args.rope_model is None else {"rope_model": args.rope_model}
    env = RopeVectorAgentEnv(args.num_envs, render_obs=False, **overrides)
    task = RopeGoalTask(
        env,
        RopeTaskConfig(horizon=args.horizon, success_bonus=args.success_bonus),
        seed=args.seed,
    )
    cfg = PPOConfig(
        rollout_steps=args.horizon,
        total_steps=args.total_steps,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    trainer = PPOTrainer(task, cfg)
    run = init_wandb(
        {
            "wandb": {
                "mode": args.wandb_mode,
                "project": args.wandb_project,
                "entity": args.wandb_entity,
            }
        },
        name=args.wandb_name,
        config={**vars(cfg), "num_envs": args.num_envs, "horizon": args.horizon},
    )
    print(
        f"PPO on rope: {args.num_envs} worlds, horizon {args.horizon}, "
        f"obs {task.obs_dim}, device {trainer.device}"
    )

    started = time.perf_counter()
    with log_path.open("w") as log:

        def on_update(entry: dict) -> None:
            elapsed = time.perf_counter() - started
            entry["elapsed_s"] = round(elapsed, 1)
            entry["steps_per_s"] = round(trainer.env_steps / max(elapsed, 1e-9), 2)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            run.log(entry)
            print(
                f"[{entry['env_steps']:>8.0f} steps] "
                f"reward {entry['mean_reward']:+.4f}  "
                f"success {entry.get('success_rate', float('nan')):.3f}  "
                f"chamfer {entry.get('final_chamfer', float('nan')):.4f}  "
                f"{entry['steps_per_s']:.1f} steps/s",
                flush=True,
            )

        trainer.train(on_update=on_update)

    torch.save(
        {"policy": trainer.policy.state_dict(), "cfg": vars(cfg), "obs_dim": task.obs_dim},
        args.out / "policy.pt",
    )
    print(f"wrote {log_path} and {args.out / 'policy.pt'}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

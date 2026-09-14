#!/usr/bin/env python
"""Score a policy on the rope task — and, crucially, score random actions too.

    # the floor every learned number has to beat
    uv run --extra envs-rope python -m jepa_agent.agents.rl_agents.evaluate \
        --policy random --episodes 20

    # a trained checkpoint, on the same goals
    uv run --extra envs-rope python -m jepa_agent.agents.rl_agents.evaluate \
        --policy outputs/rope_ppo/policy.pt --episodes 20

A success rate on its own says nothing here. Goals are rigid transforms of a
*straight* start rope, so the task is "relocate the rope without deforming it"
and reaching 2 cm of Chamfer is demanding; a low number could be the task rather
than the agent. Running identical episodes under random actions separates those
two, which is why this evaluates both through exactly the same task object,
reward, action projection and goal distribution.

Seeds are fixed, so `--policy random` and a checkpoint see the *same* starts and
goals and the comparison is paired.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask, RopeTaskConfig
from jepa_agent.envs.rope import state as rope_state
from jepa_agent.envs.rope.vector import RopeVectorAgentEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        default="random",
        help=(
            "'random' (uniform in the action box), 'null' (a degenerate "
            "zero-length sweep — the same machinery with no drag), or a path to policy.pt"
        ),
    )
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per env.")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON summary.")
    parser.add_argument(
        "--algo", default="ppo", help="Which config the checkpoint was trained with."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = RopeVectorAgentEnv(args.num_envs, render_obs=False)
    task = RopeGoalTask(env, RopeTaskConfig(horizon=args.horizon), seed=args.seed)

    policy: Any = None
    to_obs: Any = None
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.policy not in ("random", "null"):
        # Go through rsl_rl's runner rather than reconstructing the network: the
        # checkpoint's shape is the algorithm's business, and FlashSAC's actor is
        # not the same object as PPO's.
        from rsl_rl.runners import OffPolicyRunner, OnPolicyRunner

        from jepa_agent.agents.rl_agents.configs import ALGORITHMS
        from jepa_agent.agents.rl_agents.rsl_env import RopeRslVecEnv

        vec_env = RopeRslVecEnv(task, device=str(device))
        cfg = ALGORITHMS[args.algo](num_steps_per_env=args.horizon)
        runner_cls = OffPolicyRunner if args.algo == "flashsac" else OnPolicyRunner
        runner = runner_cls(vec_env, cfg, log_dir=None, device=str(device))
        runner.load(args.policy)
        policy = runner.get_inference_policy(str(device))
        to_obs = vec_env.to_obs

    rng = np.random.default_rng(args.seed)
    successes, finals, starts, diverged = [], [], [], 0
    for episode in range(args.episodes):
        obs = task.reset()
        first = task._chamfer.copy()
        for _ in range(args.horizon):
            if policy is None:
                # 'null' is a zero action, which maps to start == end at the
                # workspace centre: the arm still descends, hovers and lifts, so
                # it is a no-drag push rather than "do nothing". That makes it
                # the right null for this task — it isolates what the *sweep*
                # contributes from what merely visiting the rope does.
                action = (
                    rng.uniform(-1.0, 1.0, size=(task.num_envs, task.action_dim))
                    if args.policy == "random"
                    else np.zeros((task.num_envs, task.action_dim))
                )
            else:
                with torch.no_grad():
                    # rsl_rl's inference policy is already the deterministic
                    # head: evaluation asks what the policy believes, not how
                    # widely it is still exploring.
                    action = policy(to_obs(obs)).cpu().numpy()
            obs, _, _, info = task.step(action)
            if info["diverged"]:
                diverged += 1
                break
        else:
            successes.append(info["reached"].astype(float))
            finals.append(info["chamfer"])
            starts.append(first)
        print(f"episode {episode + 1}/{args.episodes}", flush=True)

    success = np.concatenate(successes) if successes else np.zeros(0)
    final = np.concatenate(finals) if finals else np.zeros(0)
    start = np.concatenate(starts) if starts else np.zeros(0)
    summary = {
        "policy": args.policy,
        "episodes": int(success.size),
        "success_rate": float(success.mean()) if success.size else float("nan"),
        "final_chamfer_median": float(np.median(final)) if final.size else float("nan"),
        "start_chamfer_median": float(np.median(start)) if start.size else float("nan"),
        # The honest headline when success rates are all near zero: how much
        # Chamfer the episode actually closed, start to finish.
        "median_closed": float(np.median(start - final)) if final.size else float("nan"),
        # Both, because they differ systematically: Chamfer changes are
        # heavy-tailed (a few episodes degrade badly), so the mean sits below the
        # median. Comparing one run's mean to another's median invents a gap.
        "mean_closed": float(np.mean(start - final)) if final.size else float("nan"),
        "success_threshold": rope_state.SUCCESS_CHAMFER_M,
        "diverged_episodes": diverged,
    }
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

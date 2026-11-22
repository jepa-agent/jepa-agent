"""Physics-only reversal/escape/mixture sweep; never creates a renderer. Emits JSONL."""

import argparse
import json

import numpy as np

from jepa_agent.envs.pointmaze.driving import (
    Drive,
    DriveConfig,
    DrivingDiagnostics,
    Escape,
    Mixture,
    MixtureConfig,
    ReflexConfig,
    ReflexDrive,
)
from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--drive-share", type=float, default=0.5)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    mixture_config = MixtureConfig(drive_share=args.drive_share)
    variants = (
        "drive",
        "drive_escape",
        "mixture_forward",
        "mixture_reverse",
        "mixture_reverse_escape",
        "reflex_drive",
    )
    for maze in ("u_maze", "medium"):
        for seed in args.seeds:
            for variant in variants:
                forward_only = variant == "mixture_forward"
                wrapper = PointMazeAgentEnv(
                    maze=maze,
                    view="egocentric",
                    wall_style="uniform",
                    maze_scale=2.0,
                    forward_only=forward_only,
                )
                try:
                    env = wrapper.env
                    env.return_value = "state"
                    env.seed(seed)
                    env.set_init_state(wrapper.sample_random_start_state(seed))
                    env.reset()
                    rng = np.random.RandomState(seed)
                    drive_config = DriveConfig(forward_only=forward_only)
                    if variant == "reflex_drive":
                        policy = ReflexDrive(rng, ReflexConfig())
                    elif variant.startswith("mixture"):
                        policy = Mixture(rng, mixture_config, drive_config)
                    else:
                        policy = Drive(rng, drive_config)
                    recovery = (
                        Escape(np.random.RandomState(seed), forward_only)
                        if variant.endswith("escape")
                        else None
                    )
                    diagnostics = DrivingDiagnostics()
                    for _ in range(args.steps):
                        action = policy.action(env)
                        if recovery is not None:
                            action = recovery.action(env, action)
                        env.step(action)
                        label = (
                            policy.label
                            if isinstance(policy, Mixture)
                            else ("reflex_drive" if variant == "reflex_drive" else "drive")
                        )
                        diagnostics.record(
                            env,
                            action,
                            label,
                            policy.segment_id if isinstance(policy, Mixture) else None,
                        )
                    assert env._renderer is None
                    print(
                        json.dumps(
                            dict(
                                maze=maze,
                                seed=seed,
                                variant=variant,
                                maze_scale=env.maze_scale,
                                wall_style=env.wall_style,
                                wall_friction=env.wall_friction,
                                max_turn=env.max_turn,
                                forward_only=env.forward_only,
                                action_low=env.action_low.tolist(),
                                action_high=env.action_high.tolist(),
                                policy=policy.config.manifest(),
                                drive=drive_config.manifest(),
                                escape=recovery.manifest() if recovery is not None else None,
                                **diagnostics.summary(env),
                            )
                        ),
                        flush=True,
                    )
                finally:
                    wrapper.close()


if __name__ == "__main__":
    main()

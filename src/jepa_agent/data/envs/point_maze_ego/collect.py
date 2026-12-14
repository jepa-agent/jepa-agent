"""Collect one preskipped PointMaze trajectory in the existing tensor format.

Uses outgoing packed actions and independent train/validation rollout seeds.
Run on a machine with MUJOCO_GL=egl. No rendering or torch work at import time.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jepa_agent.envs.pointmaze.env import ActionMode, View, WallStyle


def collect(
    output: Path,
    *,
    maze: str = "u_maze",
    view: View = "topdown",
    action_mode: ActionMode | None = None,
    max_turn: float = math.pi / 10,
    lateral_damping: float | None = None,
    wall_style: WallStyle = "uniform",
    wall_seed: int = 0,
    ego_fovy: float = 120.0,
    ego_cam_height: float = 0.3,
    n_landmarks: int | None = None,
    agent_radius: float | None = None,
    ego_cam_back: float | None = None,
    exploration: str | None = None,
    reflex_config: dict | None = None,
    drive_config: dict | None = None,
    mixture_config: dict | None = None,
    escape: bool = False,
    maze_scale: float = 1.0,
    density_scale: float = 1.0,
    success_radius: float | None = None,
    forward_only: bool | None = None,
    motor_gear: float | None = None,
    damping_scale: float | None = None,
    max_speed: float | None = None,
    wall_friction: float | None = None,
    seed: int = 0,
    frames: int = 5000,
    frameskip: int = 5,
    render_size: int = 224,
) -> None:
    import numpy as np
    import torch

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

    if frames < 2 or frameskip < 1 or render_size < 1:
        raise ValueError("frames >= 2, frameskip >= 1 and render_size >= 1 required")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    action_mode = action_mode or ("unicycle" if view == "egocentric" else "world")
    exploration = exploration or ("drive" if action_mode == "unicycle" else "iid")
    if exploration not in ("iid", "drive", "reflex_drive", "mixture"):
        raise ValueError("exploration must be iid, drive, reflex_drive or mixture")
    if exploration in ("drive", "reflex_drive", "mixture") and action_mode != "unicycle":
        raise ValueError("drive and reflex_drive require unicycle actions")
    policy_config = ReflexConfig(**(reflex_config or {}))
    drive_options = dict(drive_config or {})
    drive_options.setdefault("forward_only", bool(forward_only))
    if forward_only and not drive_options["forward_only"]:
        raise ValueError("reversing drive requires reversing environment bounds")
    drive_policy_config = DriveConfig(**drive_options)
    mixture_policy_config = MixtureConfig(**(mixture_config or {}))
    if escape and exploration not in ("drive", "mixture"):
        raise ValueError("escape requires drive or mixture")
    # Reserve the destination exclusively before rendering or writing anything.
    # Failed collections retain this directory and must use a fresh destination.
    output.mkdir(parents=True, exist_ok=False)
    env = PointMazeAgentEnv(
        maze=maze,
        view=view,
        action_mode=action_mode,
        max_turn=max_turn,
        lateral_damping=lateral_damping,
        wall_style=wall_style,
        wall_seed=wall_seed,
        render_size=render_size,
        ego_fovy=ego_fovy,
        ego_cam_height=ego_cam_height,
        n_landmarks=n_landmarks,
        agent_radius=agent_radius,
        ego_cam_back=ego_cam_back,
        maze_scale=maze_scale,
        density_scale=density_scale,
        success_radius=success_radius,
        forward_only=forward_only,
        motor_gear=motor_gear,
        damping_scale=damping_scale,
        max_speed=max_speed,
        wall_friction=wall_friction,
    )
    try:
        initial = env.sample_random_start_state(seed)
        obs, state = env.reset(seed, initial)
        rng = np.random.RandomState(seed)
        images = np.empty((frames, render_size, render_size, 3), dtype=np.uint8)
        states = np.empty((1, frames, len(state)), dtype=np.float32)
        actions = np.empty((1, frames, frameskip * 2), dtype=np.float32)
        policy: Drive | ReflexDrive | Mixture = (
            Drive(rng, drive_policy_config)
            if exploration == "drive"
            else ReflexDrive(rng, policy_config)
        )
        if exploration == "mixture":
            policy = Mixture(rng, mixture_policy_config, drive_policy_config, policy_config)
        recovery = (
            Escape(np.random.RandomState(seed), env.env.forward_only, policy_config.open_clearance)
            if escape
            else None
        )
        diagnostics = DrivingDiagnostics()
        for t in range(frames):
            images[t], states[0, t] = obs["visual"], state
            block = np.empty((frameskip, 2), dtype=np.float32)
            env.env.return_value = "state"
            for raw_step in range(frameskip):
                action = (
                    rng.uniform(env.action_low, env.action_high)
                    if exploration == "iid"
                    else policy.action(env.env)
                )
                if recovery is not None:
                    action = recovery.action(env.env, action)
                block[raw_step] = action
                obs, _, _, info = env.env.step(block[raw_step])
                state = info["state"]
                diagnostics.record(
                    env.env,
                    block[raw_step],
                    policy.label if isinstance(policy, Mixture) else exploration,
                    policy.segment_id if isinstance(policy, Mixture) else None,
                )
            actions[0, t] = block.ravel()
            if t + 1 < frames:
                obs["visual"] = env.env._render_frame()
        (output / "obses").mkdir(parents=True)
        torch.save(torch.from_numpy(images), output / "obses/episode_000.pth")
        torch.save(torch.from_numpy(states), output / "states.pth")
        torch.save(torch.from_numpy(actions), output / "actions.pth")
        torch.save(torch.tensor([frames], dtype=torch.int64), output / "seq_lengths.pth")
        columns = ["x", "y", "vx", "vy"]
        if view == "egocentric":
            columns += (
                ["heading", "cos_heading", "sin_heading"]
                if action_mode == "unicycle"
                else ["heading", "heading_ema_vx", "heading_ema_vy"]
            )
        manifest = dict(
            format="point-maze-tensors-v1",
            maze=maze,
            view=view,
            action_mode=env.env.action_mode,
            max_turn=env.env.max_turn,
            lateral_damping=env.env.lateral_damping,
            unicycle_control_cadence="once per env.step, before physics ticks",
            exploration=exploration,
            reflex_drive=policy_config.manifest()
            if exploration in ("reflex_drive", "mixture")
            else None,
            drive=drive_policy_config.manifest() if exploration in ("drive", "mixture") else None,
            mixture=mixture_policy_config.manifest() if exploration == "mixture" else None,
            escape=recovery.manifest() if recovery is not None else None,
            diagnostics=diagnostics.summary(env.env, block_size=frameskip),
            action_low=env.action_low.tolist(),
            action_high=env.action_high.tolist(),
            action_columns=["thrust", "turn"]
            if action_mode == "unicycle"
            else ["force_x", "force_y"],
            wall_style=env.env.wall_style,
            ego_fovy=env.env.ego_fovy,
            ego_cam_height=env.env.ego_cam_height,
            n_landmarks=env.env.n_landmarks,
            agent_radius=env.env.agent_radius,
            ego_cam_back=env.env.ego_cam_back,
            wall_seed=wall_seed,
            seed=seed,
            frames=frames,
            frameskip=frameskip,
            physics_steps_per_env_step=env.env.frame_skip,
            render_size=render_size,
            state_columns=columns,
            proprio="copy of states (existing PointMazeDataset convention)",
            heading_alpha=env.env.heading_alpha,
            action_convention="outgoing flattened raw action block; final endpoint not stored",
            initial_state=initial.tolist(),
            generator="jepa_agent.data.envs.point_maze_ego.collect",
            provenance="reconstructed documented DINO-WM protocol; legacy RNG parity unverified",
        )
        for key in (
            "maze_scale",
            "forward_only",
            "motor_gear",
            "damping_scale",
            "density_scale",
            "max_speed",
            "wall_friction",
            "success_radius",
            "dynamics_version",
        ):
            manifest[key] = getattr(env.env, key)
        manifest["coordinate_offset"] = -0.2
        manifest["sampling_clearance"] = 0.10 if view == "egocentric" else None
        manifest["sampling"] = (
            dict(
                cells="uniform walkable",
                positions="uniform within cell with rejection",
                velocity="at rest",
                heading="uniform [-pi, pi]",
            )
            if view == "egocentric"
            else "legacy"
        )
        manifest["physics_timestep"] = float(env.env.model.opt.timestep)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maze", choices=("u_maze", "medium"), default="u_maze")
    parser.add_argument("--view", choices=("topdown", "egocentric"), default="topdown")
    parser.add_argument(
        "--wall-style",
        choices=("uniform", "sparse", "dense", "unique", "landmarks"),
        default="uniform",
    )
    parser.add_argument("--action-mode", choices=("world", "unicycle"), default=None)
    parser.add_argument("--max-turn", type=float, default=math.pi / 10)
    parser.add_argument("--lateral-damping", type=float, default=None)
    parser.add_argument("--ego-fovy", type=float, default=120.0)
    parser.add_argument("--ego-cam-height", type=float, default=0.3)
    parser.add_argument("--agent-radius", type=float, default=None)
    parser.add_argument("--ego-cam-back", type=float, default=None)
    parser.add_argument("--n-landmarks", type=int, default=None)
    parser.add_argument(
        "--exploration", choices=("iid", "drive", "reflex_drive", "mixture"), default=None
    )
    parser.add_argument("--maze-scale", type=float, default=1.0)
    parser.add_argument("--density-scale", type=float, default=1.0)
    parser.add_argument("--success-radius", type=float, default=None)
    parser.add_argument("--mixture-config", type=json.loads, default=None)
    parser.add_argument("--escape", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--drive-config", type=json.loads, default=None)
    parser.add_argument("--reflex-config", type=json.loads, default=None)
    parser.add_argument("--forward-only", action=argparse.BooleanOptionalAction, default=None)
    for name in ("motor-gear", "damping-scale", "max-speed", "wall-friction"):
        parser.add_argument(f"--{name}", type=float, default=None)
    for name, default in (
        ("seed", 0),
        ("wall-seed", 0),
        ("frames", 5000),
        ("frameskip", 5),
        ("render-size", 224),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    collect(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

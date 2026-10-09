"""Collect one preskipped PointMaze trajectory in the existing tensor format.

Uses outgoing packed actions and independent train/validation rollout seeds.
Run on a machine with MUJOCO_GL=egl. No rendering or torch work at import time.
"""

import argparse
import json
import math
from pathlib import Path


def collect(
    output: Path,
    *,
    maze: str = "u_maze",
    view: str = "topdown",
    action_mode: str = "world",
    max_turn: float = math.pi / 20,
    lateral_damping: float = 0.5,
    wall_style: str = "uniform",
    wall_seed: int = 0,
    ego_fovy: float = 120.0,
    ego_cam_height: float = 0.3,
    n_landmarks: int | None = None,
    agent_radius: float | None = None,
    ego_cam_back: float = 0.0,
    exploration: str = "iid",
    drive_forward_prob: float = 0.65,
    drive_turn_smooth: float = 0.85,
    drive_turn_noise: float = 0.23,
    drive_turn_max: float = 0.5,
    seed: int = 0,
    frames: int = 5000,
    frameskip: int = 5,
    render_size: int = 224,
) -> None:
    import numpy as np
    import torch

    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    if frames < 2 or frameskip < 1 or render_size < 1:
        raise ValueError("frames >= 2, frameskip >= 1 and render_size >= 1 required")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if exploration not in ("iid", "drive"):
        raise ValueError("exploration must be iid or drive")
    if exploration == "drive" and action_mode != "unicycle":
        raise ValueError("exploration=drive is for action_mode=unicycle")
    for name, value in (
        ("drive_forward_prob", drive_forward_prob),
        ("drive_turn_smooth", drive_turn_smooth),
        ("drive_turn_max", drive_turn_max),
    ):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if not math.isfinite(drive_turn_noise) or drive_turn_noise < 0:
        raise ValueError("drive_turn_noise must be nonnegative and finite")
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
    )
    try:
        initial = env.sample_random_start_state(seed)
        obs, state = env.reset(seed, initial)
        rng = np.random.RandomState(seed)
        images = np.empty((frames, render_size, render_size, 3), dtype=np.uint8)
        states = np.empty((1, frames, len(state)), dtype=np.float32)
        actions = np.empty((1, frames, frameskip * 2), dtype=np.float32)
        turn = 0.0
        for t in range(frames):
            images[t], states[0, t] = obs["visual"], state
            if exploration == "iid":
                block = rng.uniform(-1, 1, (frameskip, 2)).astype(np.float32)
            else:
                # Car-like exploration: one (thrust, turn) held for the whole stored
                # step; thrust slightly forward-biased, turn a gentle smoothed random
                # walk (AR(1), clipped), so the agent drives in soft arcs.
                sign = 1.0 if rng.uniform() < drive_forward_prob else -1.0
                thrust = sign * rng.uniform(0.3, 1.0)
                turn = drive_turn_smooth * turn + drive_turn_noise * rng.uniform(-1, 1)
                turn = float(np.clip(turn, -drive_turn_max, drive_turn_max))
                block = np.tile(np.array([thrust, turn], dtype=np.float32), (frameskip, 1))
            actions[0, t] = block.ravel()
            # Integrate all raw actions; only render the next stored frame.
            env.env.return_value = "state"
            for action in block:
                obs, _, _, info = env.env.step(action)
                state = info["state"]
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
            drive=dict(
                forward_prob=drive_forward_prob,
                turn_smooth=drive_turn_smooth,
                turn_noise=drive_turn_noise,
                turn_max=drive_turn_max,
            )
            if exploration == "drive"
            else None,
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
            heading_alpha=(
                env.env.heading_alpha if view == "egocentric" and action_mode == "world" else None
            ),
            action_convention="outgoing flattened raw action block; final endpoint not stored",
            initial_state=initial.tolist(),
            generator="scripts/collect_pointmaze.py",
            provenance="reconstructed documented DINO-WM protocol; legacy RNG parity unverified",
        )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maze", choices=("u_maze", "medium"), default="u_maze")
    parser.add_argument("--view", choices=("topdown", "egocentric"), default="topdown")
    parser.add_argument(
        "--wall-style", choices=("uniform", "sparse", "dense", "landmarks"), default="uniform"
    )
    parser.add_argument("--action-mode", choices=("world", "unicycle"), default="world")
    parser.add_argument("--max-turn", type=float, default=math.pi / 20)
    parser.add_argument("--lateral-damping", type=float, default=0.5)
    parser.add_argument("--ego-fovy", type=float, default=120.0)
    parser.add_argument("--ego-cam-height", type=float, default=0.3)
    parser.add_argument("--agent-radius", type=float, default=None)
    parser.add_argument("--ego-cam-back", type=float, default=0.0)
    parser.add_argument("--n-landmarks", type=int, default=None)
    parser.add_argument("--exploration", choices=("iid", "drive"), default="iid")
    parser.add_argument("--drive-forward-prob", type=float, default=0.65)
    parser.add_argument("--drive-turn-smooth", type=float, default=0.85)
    parser.add_argument("--drive-turn-noise", type=float, default=0.23)
    parser.add_argument("--drive-turn-max", type=float, default=0.5)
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

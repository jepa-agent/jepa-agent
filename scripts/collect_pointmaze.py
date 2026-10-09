"""Collect one preskipped PointMaze trajectory in the existing tensor format.

Uses outgoing packed actions and independent train/validation rollout seeds.
Run on a machine with MUJOCO_GL=egl. No rendering or torch work at import time.
"""

import argparse
import json
import math
from pathlib import Path

# Turn smoothing maps the old stored-step AR(1) (A=0.85 at frameskip 5) to a per-env-step
# coefficient with the same lag-five correlation. Innovations are Student-t (heavy tails, so
# the data reaches the whole action box); a noise value is the half-width of the uniform
# distribution with the same scale, i.e. innovation = noise * t(df) / sqrt(3).
DRIVE_TURN_SMOOTH = 0.85 ** (1 / 5)
DRIVE_TURN_NOISE = 0.8 * 0.23 * math.sqrt((1 - DRIVE_TURN_SMOOTH**2) / (1 - 0.85**2))
DRIVE_THRUST_NOISE = 0.12


def _reflect(x, bound):
    """Fold x back into [-bound, bound] (no probability mass piles up at the bounds)."""
    if bound <= 0:
        return 0.0
    period = 4 * bound
    y = (x + bound) % period
    return (y if y <= 2 * bound else period - y) - bound


def drive_actions(
    rng,
    *,
    reversal_rate=0.01,
    thrust_mean=0.6,
    thrust_smooth=0.95,
    thrust_noise=DRIVE_THRUST_NOISE,
    turn_smooth=DRIVE_TURN_SMOOTH,
    turn_noise=DRIVE_TURN_NOISE,
    turn_max=1.0,
    innovation_df=2.0,
):
    """Yield raw actions continuously across stored blocks, without simulator imports.

    Forward -> reverse probability is reversal_rate per env step; reverse ->
    forward is four times that, giving 80% forward target occupancy. Thrust and
    turn are AR(1) processes with Student-t innovations, reflected at the action
    bounds (thrust [-1, 1], turn ±turn_max).
    """
    scale = 1 / math.sqrt(3)
    thrust, turn, direction = thrust_mean, 0.0, 1
    while True:
        if rng.uniform() < reversal_rate * (1 if direction == 1 else 4):
            direction *= -1
        thrust = (
            thrust_smooth * thrust
            + (1 - thrust_smooth) * direction * thrust_mean
            + thrust_noise * scale * rng.standard_t(innovation_df)
        )
        thrust = _reflect(thrust, 1.0)
        turn = turn_smooth * turn + turn_noise * scale * rng.standard_t(innovation_df)
        turn = _reflect(turn, turn_max)
        yield float(thrust), float(turn)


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
    drive_reversal_rate: float = 0.01,
    drive_thrust_mean: float = 0.6,
    drive_thrust_smooth: float = 0.95,
    drive_thrust_noise: float = DRIVE_THRUST_NOISE,
    drive_turn_smooth: float = DRIVE_TURN_SMOOTH,
    drive_turn_noise: float = DRIVE_TURN_NOISE,
    drive_turn_max: float = 1.0,
    drive_innovation_df: float = 2.0,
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
        ("drive_thrust_mean", drive_thrust_mean),
        ("drive_thrust_smooth", drive_thrust_smooth),
        ("drive_turn_smooth", drive_turn_smooth),
        ("drive_turn_max", drive_turn_max),
    ):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if not math.isfinite(drive_innovation_df) or drive_innovation_df <= 0:
        raise ValueError("drive_innovation_df must be positive and finite")
    if not math.isfinite(drive_reversal_rate) or not 0 <= drive_reversal_rate <= 0.25:
        raise ValueError("drive_reversal_rate must be finite and in [0, 0.25]")
    for name, value in (
        ("drive_turn_noise", drive_turn_noise),
        ("drive_thrust_noise", drive_thrust_noise),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be nonnegative and finite")
    drive = dict(
        reversal_rate=drive_reversal_rate,
        thrust_mean=drive_thrust_mean,
        thrust_smooth=drive_thrust_smooth,
        thrust_noise=drive_thrust_noise,
        turn_smooth=drive_turn_smooth,
        turn_noise=drive_turn_noise,
        turn_max=drive_turn_max,
        innovation_df=drive_innovation_df,
    )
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
        drive_stream = drive_actions(rng, **drive)
        for t in range(frames):
            images[t], states[0, t] = obs["visual"], state
            if exploration == "iid":
                block = rng.uniform(-1, 1, (frameskip, 2)).astype(np.float32)
            else:
                block = np.array([next(drive_stream) for _ in range(frameskip)], dtype=np.float32)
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
            drive=drive if exploration == "drive" else None,
            action_low=[-1.0, -1.0],
            action_high=[1.0, 1.0],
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
        "--wall-style",
        choices=("uniform", "sparse", "dense", "unique", "landmarks"),
        default="uniform",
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
    parser.add_argument("--drive-reversal-rate", type=float, default=0.01)
    parser.add_argument("--drive-thrust-mean", type=float, default=0.6)
    parser.add_argument("--drive-thrust-smooth", type=float, default=0.95)
    parser.add_argument("--drive-thrust-noise", type=float, default=DRIVE_THRUST_NOISE)
    parser.add_argument("--drive-turn-smooth", type=float, default=DRIVE_TURN_SMOOTH)
    parser.add_argument("--drive-turn-noise", type=float, default=DRIVE_TURN_NOISE)
    parser.add_argument("--drive-turn-max", type=float, default=1.0)
    parser.add_argument("--drive-innovation-df", type=float, default=2.0)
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

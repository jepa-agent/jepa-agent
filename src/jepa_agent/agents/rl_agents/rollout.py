"""Record a policy's episode as a video, so a training run can be watched.

A scalar curve cannot tell you *why* a rope policy is stuck — whether it misses
the rope, shoves it off the table, or nudges it correctly but too slowly. One
rendered episode answers that in seconds, which is why this runs periodically
during training rather than only at the end.

Frames come from the batched env's own tiled camera, taking world 0's tile, with
the goal drawn beside it. Rendering every simulated frame of every world would
cost more than the physics, so only every ``stride``-th frame is captured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask
from jepa_agent.envs.rope import state as rope_state


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    """Caption a panel. Falls back to the bare frame if Pillow is absent."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:  # pragma: no cover - cosmetic only
        return frame
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 22], fill=(20, 20, 20))
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:  # Pillow < 10 has no sized default font
        font = ImageFont.load_default()
    draw.text((6, 3), text, fill=(240, 240, 240), font=font)
    return np.asarray(image)


def record_episode(
    task: RopeGoalTask,
    policy: Any | None,
    path: Path,
    *,
    stride: int = 4,
    camera: str = "scene",
    fps: int = 30,
    device: Any = None,
    to_obs: Any = None,
) -> dict[str, float]:
    """Run one deterministic episode in world 0 and write it to ``path``.

    ``policy`` is any callable returning actions, or ``None`` for uniform random
    actions — the comparison worth watching. ``to_obs`` converts the task's numpy
    observation into whatever the policy consumes; rsl_rl models take a grouped
    ``TensorDict``, so pass ``RopeRslVecEnv.to_obs``.

    Returns the episode's metrics so the caller can log them next to the video.
    """
    import imageio.v3 as iio
    import torch

    env = task.env
    was_rendering = env.render_obs
    env.render_obs = False  # frames are captured here, not through the obs dict
    frames: list[np.ndarray] = []
    counter = {"n": 0}

    obs = task.reset()
    start_chamfer = task._chamfer.copy()
    # The goal panel is the same frame an agent would be shown as its ObsGoal:
    # the env rendered at the goal state (docs/envs/rope.md).
    goal_panel = None
    try:
        current = env.scene.rope_state()
        env.scene.reset(task._goals)
        goal_panel = _label(env.scene.render(camera)[0], "GOAL")
        env.scene.reset(current)
    except Exception:  # rendering a goal is a nicety, never a reason to fail
        goal_panel = None

    def on_frame() -> None:
        counter["n"] += 1
        if counter["n"] % stride:
            return
        view = _label(env.scene.render(camera)[0], f"step {task._step}")
        frames.append(view if goal_panel is None else np.concatenate([view, goal_panel], axis=1))

    info: dict[str, Any] = {}
    for _ in range(task.cfg.horizon):
        if policy is None:
            action = np.random.default_rng(0).uniform(-1, 1, (task.num_envs, task.action_dim))
        else:
            with torch.no_grad():
                obs_in = (
                    to_obs(obs)
                    if to_obs is not None
                    else torch.as_tensor(obs, dtype=torch.float32, device=device)
                )
                action = policy(obs_in).cpu().numpy()
        obs, _, _, info = task.step(action, on_frame=on_frame)
        if info.get("diverged"):
            break

    env.render_obs = was_rendering
    if frames:
        path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264")

    final = info.get("chamfer", start_chamfer)
    return {
        "video_start_chamfer": float(start_chamfer[0]),
        "video_final_chamfer": float(final[0]),
        "video_closed": float(start_chamfer[0] - final[0]),
        "video_success": float(info.get("reached", np.zeros(1))[0]),
        "video_frames": float(len(frames)),
        "success_threshold": rope_state.SUCCESS_CHAMFER_M,
    }

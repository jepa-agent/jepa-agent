#!/usr/bin/env python
"""Render a video of the Franka executing random push actions in the rope env.

Writes two files: a three-panel ``<name>.mp4`` — wide scene view, the exact
224x224 frame the env returns as ``obs["visual"]``, and the goal — and
``<name>_obs.mp4`` (the observation stream alone). Both are raytraced headlessly
by Warp, so this runs over SSH and on cluster nodes with no display.

The goal panel is the env rendered *at the goal state*, which is how the agent is
shown a goal: `planning.tasks.from_random_state` calls
``env.reset(seed, state_g)`` and keeps that frame as an ``ObsGoal``. The goal is
never drawn into the observation itself — it is a separate image, and the
privileged ``state_g`` behind it is what ``env.evaluate`` scores against.

    uv run --extra envs-rope python scripts/render_rope_rollout.py --pushes 8

Actions come from the env's own sampler, a port of DINO-WM's
``sample_deform_actions``: uniformly random sweeps across the table would almost
never touch the rope, so each push is aimed *through* a randomly chosen rope
segment (docs/envs/rope.md).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jepa_agent.envs.rope import state as rope_state
from jepa_agent.envs.rope.config import ROPE_MODELS, RopeSceneConfig
from jepa_agent.envs.rope.wrapper import RopeAgentEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rope-model",
        choices=list(ROPE_MODELS),
        default=RopeSceneConfig().rope_model,
        help="Which rope model to simulate.",
    )
    parser.add_argument("--pushes", type=int, default=8, help="Push primitives to execute.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/rope/rope_random_actions.mp4"),
        help="Output path; the observation-only video is written alongside it.",
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        help="Capture one video frame per N simulation frames (1 = 60 fps real time).",
    )
    return parser.parse_args()


def label(frame: np.ndarray, text: str) -> np.ndarray:
    """Caption a panel, so the three views are not guesswork."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 28], fill=(20, 20, 20))
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:  # Pillow < 10 has no sized default font
        font = ImageFont.load_default()
    draw.text((8, 5), text, fill=(235, 235, 235), font=font)
    return np.asarray(image)


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    env = RopeAgentEnv(rope_model=args.rope_model)
    scene = env.scene
    fps = max(1, scene.cfg.fps // args.render_every)

    start = env.sample_random_start_state(args.seed)
    goal = env.sample_random_goal_state(args.seed, start)

    # The goal panel: the env rendered at the goal state, exactly as
    # planning.tasks.from_random_state builds the ObsGoal the agent is shown.
    goal_obs, _ = env.reset(args.seed, goal)
    scale = scene.cfg.scene_image_size // goal_obs["visual"].shape[0]
    goal_panel = label(
        goal_obs["visual"].repeat(scale, axis=0).repeat(scale, axis=1),
        "GOAL  (env rendered at state_g)",
    )

    env.reset(args.seed, start)

    wide_frames: list[np.ndarray] = []
    obs_frames: list[np.ndarray] = []
    counter = {"n": 0}

    def capture() -> None:
        """Grab both cameras for this simulation frame."""
        counter["n"] += 1
        if counter["n"] % args.render_every:
            return
        obs = scene.render("obs")
        obs_frames.append(obs)
        # Integer upscale, so the panel shows the observation's true resolution
        # rather than an interpolated flattery of it.
        panel = label(obs.repeat(scale, axis=0).repeat(scale, axis=1), "OBSERVATION  (224x224)")
        scene_panel = label(scene.render("scene"), f"SCENE  ({args.rope_model})")
        wide_frames.append(np.concatenate([scene_panel, panel, goal_panel], axis=1))

    capture()
    rng = np.random.default_rng(args.seed)
    started = time.time()
    for index in range(args.pushes):
        action = rope_state.sample_push_action(rng, scene.rope_state())
        scene.push(np.clip(action, env.action_low, env.action_high), on_frame=capture)
        result = env.evaluate(scene.rope_state(), goal)
        print(
            f"push {index + 1}/{args.pushes} "
            f"({action[0]:+.3f},{action[1]:+.3f}) -> ({action[2]:+.3f},{action[3]:+.3f})  "
            f"chamfer-to-goal {result.metrics['chamfer_distance']:.4f} m  "
            f"frames {len(wide_frames)}"
        )

    obs_path = args.out.with_name(f"{args.out.stem}_obs{args.out.suffix}")
    iio.imwrite(args.out, np.stack(wide_frames), fps=fps, codec="libx264")
    iio.imwrite(obs_path, np.stack(obs_frames), fps=fps, codec="libx264")
    print(
        f"\n{len(wide_frames)} frames in {time.time() - started:.1f}s\n"
        f"  {args.out}  ({wide_frames[0].shape[1]}x{wide_frames[0].shape[0]}, {fps} fps)\n"
        f"  {obs_path}  ({obs_frames[0].shape[1]}x{obs_frames[0].shape[0]}, {fps} fps)"
    )


if __name__ == "__main__":
    main()

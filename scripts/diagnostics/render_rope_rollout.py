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

    uv run --extra envs-isaaclab python scripts/diagnostics/render_rope_rollout.py --pushes 8

Actions come from the env's own sampler: uniformly random sweeps across the table
would almost never touch the rope, so each push is aimed *through* a randomly
chosen rope segment (docs/envs/rope.md).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jepa_agent.envs.isaaclab.rope import state as rope_state
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pushes", type=int, default=8, help="Push primitives to execute.")
    parser.add_argument(
        "--environment-preview",
        action="store_true",
        help="Show wide scene and workspace only, without a planning goal or outcome label.",
    )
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
    args = parser.parse_args()
    if args.render_every < 1 or args.pushes < 1:
        parser.error("pushes and render-every must be positive")
    return args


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

    env = RopeAgentEnv()
    scene = env.scene
    fps = max(1, scene.cfg.fps // args.render_every)

    start = env.sample_random_start_state(args.seed)
    goal = None if args.environment_preview else env.sample_random_goal_state(args.seed, start)

    # The goal panel: the env rendered at the goal state, exactly as
    # planning.tasks.from_random_state builds the ObsGoal the agent is shown.
    scale = scene.cfg.scene_image_size // env.image_size
    goal_panel = None
    if goal is not None:
        goal_obs, _ = env.reset(args.seed, goal)
        goal_panel = label(
            goal_obs["visual"].repeat(scale, axis=0).repeat(scale, axis=1),
            "GOAL  (env rendered at state_g)",
        )

    env.reset(args.seed, start)

    wide_frames: list[np.ndarray] = []
    obs_frames: list[np.ndarray] = []
    counter = {"n": 0}

    def capture(force: bool = False) -> None:
        """Grab both cameras for this simulation frame."""
        counter["n"] += 1
        if not force and counter["n"] % args.render_every:
            return
        obs = scene.render("obs")[0]
        obs_frames.append(obs)
        # Integer upscale, so the panel shows the observation's true resolution
        # rather than an interpolated flattery of it.
        panel = label(obs.repeat(scale, axis=0).repeat(scale, axis=1), "OBSERVATION  (224x224)")
        scene_panel = label(scene.render("scene")[0], "SCENE")
        panels = [scene_panel, panel]
        if goal_panel is not None:
            panels.append(goal_panel)
        wide_frames.append(np.concatenate(panels, axis=1))

    capture(force=True)
    rng = np.random.default_rng(args.seed)
    actions = []
    states = [start.tolist()]
    started = time.time()
    for index in range(args.pushes):
        action = rope_state.sample_push_action(rng, scene.rope_state()[0], config=scene.cfg)
        scene.push(np.clip(action, env.action_low, env.action_high)[None], on_frame=capture)
        state = scene.rope_state()[0]
        if not np.isfinite(state).all():
            raise RuntimeError("nonfinite rope state during preview")
        actions.append(action.tolist())
        states.append(state.tolist())
        distance = (
            ""
            if goal is None
            else f"chamfer-to-goal {env.evaluate(state, goal).metrics['chamfer_distance']:.4f} m  "
        )
        print(
            f"push {index + 1}/{args.pushes} "
            f"({action[0]:+.3f},{action[1]:+.3f}) -> ({action[2]:+.3f},{action[3]:+.3f})  "
            f"{distance}"
            f"frames {len(wide_frames)}"
        )

    obs_path = args.out.with_name(f"{args.out.stem}_obs{args.out.suffix}")
    encoding = {
        "fps": fps,
        "codec": "libx264",
        "output_params": ["-movflags", "+faststart", "-threads", "1"],
    }
    iio.imwrite(args.out, np.stack(wide_frames), **encoding)
    iio.imwrite(obs_path, np.stack(obs_frames), **encoding)
    poster = args.out.with_suffix(".jpg")
    iio.imwrite(poster, wide_frames[0])
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {
                "kind": "environment" if args.environment_preview else "random_pushes",
                "seed": args.seed,
                "steps": args.pushes,
                "fps": fps,
                "frames": len(wide_frames),
                "video": args.out.name,
                "poster": poster.name,
                "observation_video": obs_path.name,
                "aspect_ratio": f"{wide_frames[0].shape[1]} / {wide_frames[0].shape[0]}",
                "scene_config": asdict(scene.cfg),
                "actions": actions,
                "states": states,
            },
            indent=2,
        )
        + "\n"
    )
    env.close()
    print(
        f"\n{len(wide_frames)} frames in {time.time() - started:.1f}s\n"
        f"  {args.out}  ({wide_frames[0].shape[1]}x{wide_frames[0].shape[0]}, {fps} fps)\n"
        f"  {obs_path}  ({obs_frames[0].shape[1]}x{obs_frames[0].shape[0]}, {fps} fps)"
    )


if __name__ == "__main__":
    main()

"""Render dataset or planning-NPZ actions beside a geometry diagnostic view.

Dataset inputs contain manifest.json/states.pth/actions.pth. Planning NPZ inputs
contain exec_actions (B,T,2) and optional states (B,T+1,S); an episodes.npz row is
cut at its executed length (num_fs_actions * frameskip). Without states,
--task-spec supplies the starting pose for replay. Planning inputs require
--manifest from the matching collection. Uses raw poses and controls only; no world-model inference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from jepa_agent.envs.pointmaze.env import MAZE_SPECS, WALL, PointMazeEnv
from jepa_agent.envs.pointmaze.manifest import CONTRACT_KEYS, validate_environment


def diagnostic_frame(env, action, size):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(canvas)
    extent = np.array(env.maze_arr.shape) * env.maze_scale
    factor = (size - 32) / max(extent)
    origin = env.maze_scale * -0.7

    def pixel(xy):
        return tuple((16 + (np.asarray(xy) - origin) * factor).tolist())

    for cell in np.argwhere(env.maze_arr == WALL):
        center = env.maze_scale * (cell - 0.2)
        draw.rectangle(
            [pixel(center - env.maze_scale / 2), pixel(center + env.maze_scale / 2)], fill="#777777"
        )
    xy = env.data.qpos
    radius = env.agent_radius
    draw.ellipse([pixel(xy - radius), pixel(xy + radius)], fill="#dba600")
    for vector, color in (
        (np.array([np.cos(env.heading), np.sin(env.heading)]), "#e03b30"),
        (env.data.qvel / 5, "#146dc4"),
    ):
        end = xy + vector
        draw.line([pixel(xy), pixel(end)], fill=color, width=3)
        norm = np.linalg.norm(vector)
        if norm > 1e-8:
            unit = vector / norm
            side = np.array([-unit[1], unit[0]])
            draw.polygon(
                [
                    pixel(end),
                    pixel(end - 0.2 * unit + 0.1 * side),
                    pixel(end - 0.2 * unit - 0.1 * side),
                ],
                fill=color,
            )
    draw.rectangle([(0, size - 44), (size, size)], fill="white")
    draw.text((5, size - 42), f"thrust {action[0]:+.2f}  turn {action[1]:+.2f}", fill="black")
    draw.text(
        (5, size - 28),
        f"speed {np.linalg.norm(env.data.qvel):.2f}  clearance {env.geometry.clearance(xy):.2f}",
        fill="black",
    )
    draw.text((5, size - 14), "red: heading   blue: velocity / 5", fill="black")
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--task-spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--max-steps", type=int, default=1800)
    args = parser.parse_args()
    import imageio.v2 as imageio
    import torch

    manifest_path = args.manifest or args.input / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if args.input.is_dir():
        states = torch.load(args.input / "states.pth", weights_only=True, mmap=True)[
            args.episode
        ].numpy()
        actions = torch.load(args.input / "actions.pth", weights_only=True, mmap=True)[
            args.episode
        ].numpy()
        cadence = manifest["frameskip"]
        actions = actions.reshape(-1, 2)
    else:
        with np.load(args.input, allow_pickle=False) as dump:
            actions = dump["exec_actions"][args.episode]
            if "num_fs_actions" in dump:  # episodes.npz rows are NaN past the executed length
                actions = actions[: dump["num_fs_actions"][args.episode] * dump["frameskip"]]
            if "states" in dump:
                states, cadence = dump["states"][args.episode], 1
            else:
                if args.task_spec is None:
                    parser.error("planning dump without states requires --task-spec")
                with np.load(args.task_spec, allow_pickle=False) as tasks:
                    states = tasks["state_0"][args.episode : args.episode + 1]
                cadence = max(len(actions), 1)
    kwargs = {
        key: manifest[key]
        for key in CONTRACT_KEYS
        if key not in ("action_low", "action_high", "dynamics_version")
    }
    kwargs["maze_spec"] = MAZE_SPECS.get(manifest["maze"], manifest["maze"])
    env = PointMazeEnv(**kwargs, render_size=args.size)
    validate_environment(manifest, env)
    try:
        env.prepare_for_render()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            args.output, fps=1 / (env.frame_skip * env.model.opt.timestep)
        ) as writer:
            for step, action in enumerate(actions[: args.max_steps]):
                if step % cadence == 0:
                    env.set_state(states[step // cadence])
                writer.append_data(
                    np.concatenate(
                        [env._render_frame(), diagnostic_frame(env, action, args.size)], axis=1
                    )
                )
                env.return_value = "state"
                env.step(action)
    finally:
        env.close()


if __name__ == "__main__":
    main()

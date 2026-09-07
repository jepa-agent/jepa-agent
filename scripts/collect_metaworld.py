"""Collect Meta-World MT50 scripted-expert demos -> jepa-agent on-disk dataset layout.

Any MT50 task; the scripted oracle is looked up from ``metaworld.policies.ENV_POLICY_MAP``. Writes
under ``$DATASET_DIR/metaworld_<slug>/`` (slug = task, ``-v3`` stripped, ``-``->``_``):
  states.pth (N,Tmax,Ds)  actions.pth (N,Tmax,Da)  proprios.pth (N,Tmax,Dp)
  seq_lengths.pth (tensor)  obses/episode_XXX.pth (seq_len,H,W,C) uint8
Read back by ``jepa_agent.data.envs.metaworld.MetaworldDataset``.

Options: --cameras (multi-view -> obses_<cam>/), --depth (depths_<cam>/), --action_noise
(noisy demos), --proprio_mode {hand4,full39}, --task_split {train,test}, --render_size,
--viz (gif per view).
Wheel-safe (absolute imports; installed jepa_agent). Run inside the jepa-agent enroot venv. E.g.:
  python scripts/collect_metaworld.py --task pick-place-v3 --n_episodes 2 --viz
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

from jepa_agent.envs.metaworld.env import MetaworldEnv


def task_slug(task: str) -> str:
    return "metaworld_" + task.replace("-v3", "").replace("-", "_")


def collect(
    task: str,
    out_dir: str,
    cameras=("corner",),
    n_episodes: int = 2,
    render_size: int = 224,
    max_steps: int = 200,
    seed: int = 0,
    depth: bool = False,
    action_noise: float = 0.0,
    proprio_mode: str = "hand4",
    task_split: str = "train",
    stop_on_success: bool = True,
    viz: bool = False,
) -> float:
    from metaworld.policies import ENV_POLICY_MAP

    if task not in ENV_POLICY_MAP:
        raise ValueError(f"unknown task {task!r} (not in metaworld.policies.ENV_POLICY_MAP)")
    cameras = list(cameras)
    out = Path(out_dir)
    env = MetaworldEnv(
        task_name=task,
        cameras=cameras,
        render_size=render_size,
        max_steps=max_steps,
        seed=seed,
        depth=depth,
        proprio_mode=proprio_mode,
        task_split=task_split,
    )
    try:
        policy = ENV_POLICY_MAP[task]()

        img_keys = ["visual"] + [f"visual_{c}" for c in cameras[1:]]
        depth_keys = [f"depth_{c}" for c in cameras] if depth else []
        dir_for = {"visual": "obses"}
        key_cam = {"visual": cameras[0]}
        for c in cameras[1:]:
            dir_for[f"visual_{c}"] = f"obses_{c}"
            key_cam[f"visual_{c}"] = c
        for c in cameras:
            dir_for[f"depth_{c}"] = f"depths_{c}"
        for d in set(dir_for.values()):
            (out / d).mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(seed)
        states_list, proprios_list, actions_list, seq_lengths = [], [], [], []
        n_success = 0
        first_frames = None
        for i in range(n_episodes):
            env.seed(seed + i)
            env.set_init_state(None)
            obs, state = env.reset()
            frames = {k: [obs[k]] for k in img_keys + depth_keys}
            proprios, states, actions = [obs["proprio"]], [state], []
            succeeded = False
            for _ in range(max_steps):
                a = np.asarray(policy.get_action(env._last_obs), dtype=np.float32)
                if action_noise > 0:
                    a = a + action_noise * rng.standard_normal(a.shape).astype(np.float32)
                a = np.clip(a, -1.0, 1.0)
                obs, _reward, done, info = env.step(a)
                actions.append(a)
                for k in img_keys + depth_keys:
                    frames[k].append(obs[k])
                proprios.append(obs["proprio"])
                states.append(info["state"])
                if info.get("success", 0) > 0:
                    succeeded = True
                    if stop_on_success:
                        break
                if done:
                    break
            n_success += int(succeeded)
            actions.append(np.zeros(env.action_dim, dtype=np.float32))
            for k in img_keys:
                torch.save(
                    torch.from_numpy(np.stack(frames[k]).astype(np.uint8)),
                    out / dir_for[k] / f"episode_{i:03d}.pth",
                )
            for k in depth_keys:
                torch.save(
                    torch.from_numpy(np.stack(frames[k]).astype(np.float32)),
                    out / dir_for[k] / f"episode_{i:03d}.pth",
                )
            if i == 0:
                first_frames = frames
            states_list.append(np.stack(states).astype(np.float32))
            proprios_list.append(np.stack(proprios).astype(np.float32))
            actions_list.append(np.stack(actions).astype(np.float32))
            seq_lengths.append(len(states))

        Tmax = max(seq_lengths)

        def pad(lst, D):
            arr = np.zeros((len(lst), Tmax, D), dtype=np.float32)
            for j, a in enumerate(lst):
                arr[j, : a.shape[0]] = a
            return torch.from_numpy(arr)

        torch.save(pad(states_list, states_list[0].shape[1]), out / "states.pth")
        torch.save(pad(proprios_list, proprios_list[0].shape[1]), out / "proprios.pth")
        torch.save(pad(actions_list, env.action_dim), out / "actions.pth")
        torch.save(torch.tensor(seq_lengths, dtype=torch.long), out / "seq_lengths.pth")
        sr = n_success / n_episodes
        print(
            f"[collect] {task}: {n_episodes} eps -> {out}  cameras={cameras} depth={depth} "
            f"noise={action_noise} proprio={proprio_mode}({proprios_list[0].shape[1]}) "
            f"split={task_split} state_dim={states_list[0].shape[1]} Tmax={Tmax} success={sr:.2f}",
            flush=True,
        )

        if viz and first_frames is not None:
            import imageio

            slug = task_slug(task)
            for k in img_keys:
                gif = out / f"viz_{slug}_{key_cam[k]}.gif"
                imageio.mimsave(gif, list(first_frames[k]), duration=0.05)  # frames already upright
                print(f"[collect] wrote {gif}", flush=True)
        return sr
    finally:
        env.close()  # free the MuJoCo GL context (safe for repeated in-process collection)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, help="e.g. pick-place-v3 (key in ENV_POLICY_MAP)")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--cameras", default="corner")
    p.add_argument("--n_episodes", type=int, default=2)
    p.add_argument("--render_size", type=int, default=224)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", action="store_true")
    p.add_argument("--action_noise", type=float, default=0.0)
    p.add_argument("--proprio_mode", default="hand4", choices=["hand4", "full39"])
    p.add_argument("--task_split", default="train", choices=["train", "test"])
    p.add_argument("--viz", action="store_true")
    args = p.parse_args()
    out = args.out_dir or os.path.join(os.environ.get("DATASET_DIR", "data"), task_slug(args.task))
    collect(
        args.task,
        out,
        cameras=[c for c in args.cameras.split(",") if c],
        n_episodes=args.n_episodes,
        render_size=args.render_size,
        max_steps=args.max_steps,
        seed=args.seed,
        depth=args.depth,
        action_noise=args.action_noise,
        proprio_mode=args.proprio_mode,
        task_split=args.task_split,
        viz=args.viz,
    )


if __name__ == "__main__":
    main()

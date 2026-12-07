r"""Collect Meta-World scripted-expert demos into a LeRobot v3.0 collection.

Any MT50 task; the scripted oracle is looked up from ``metaworld.policies.ENV_POLICY_MAP``.
Drives the raw sim behind :class:`~jepa_agent.envs.metaworld.wrapper.MetaworldAgentEnv` (so the
state vector + rendering match the env exactly). Episodes go to a raw staging folder beside
``<out_dir>`` (``states.pth``, ``actions.pth``, ``proprios.pth``, ``seq_lengths.pth``,
``obses/episode_XXX.pth`` and a ``manifest.json`` of conventions and per-episode labels:
success / seed / variation), which the frames-kind converter (:mod:`jepa_agent.data.lerobot`)
turns into ``<out_dir>/{train,val}`` (a seeded 0.9 split) for
:mod:`jepa_agent.data.envs.metaworld`; the manifest rides in the sidecar.

Actions are OUTGOING (``action[t]`` is taken from frame ``t``; a trailing zero action pads the
last frame). Wheel-safe (absolute imports); run inside the jepa-agent venv with ``MUJOCO_GL=egl``.
Multi-camera / depth are intentionally not collected here (one goal camera, matching the env).

  MUJOCO_GL=egl uv run --extra envs-metaworld --extra train \
    python -m jepa_agent.data.envs.metaworld.collect --task drawer-open-v3 --out_dir DIR
"""

import argparse
import json
import os
import shutil
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

from jepa_agent.data.lerobot import collection_out, convert_staged, recover_replaced, staging_path
from jepa_agent.envs.metaworld.state import MT50_TASKS, OBS_DIM, STATE_HEAD, SUCCESS_IDX, slug
from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv
from jepa_agent.hub import lock_beside


def collect(
    task: str,
    out_dir: str,
    n_episodes: int = 5,
    image_size: int = 224,
    max_steps: int = 200,
    seed: int = 0,
    action_noise: float = 0.0,
    stop_on_success: bool = True,
) -> float:
    """Collect ``n_episodes`` scripted demos for ``task`` -> ``out_dir``; returns success rate."""
    from metaworld.policies import ENV_POLICY_MAP

    if task not in MT50_TASKS:
        raise ValueError(f"unknown task {task!r} (not in MT50_TASKS)")
    if task not in ENV_POLICY_MAP:
        raise ValueError(f"no scripted oracle for {task!r} in metaworld.policies.ENV_POLICY_MAP")

    final = collection_out(out_dir)  # resolved first: convert_staged replaces this folder
    final.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_beside(final)
    try:
        recover_replaced(final)
        if final.exists():
            raise FileExistsError(f"{final} exists")
        out = staging_path(final)
        if out.exists():  # left by an interrupted run
            shutil.rmtree(out)
        (out / "obses").mkdir(parents=True)
        env = MetaworldAgentEnv(
            task=slug(task), image_size=image_size, max_episode_steps=max_steps, seed=seed
        )
        rng = np.random.default_rng(seed)
        try:
            # metaworld types the map value as the ABC Policy; the entries are concrete at runtime
            policy: Any = ENV_POLICY_MAP[task]()  # type: ignore[abstract]
            sim = env.env  # raw MT1 Sawyer env (lazy-built)
            variations = env._tasks

            states_l, proprios_l, actions_l, seq_lengths = [], [], [], []
            ep_success, ep_seed, ep_variation = [], [], []
            n_success = 0
            for i in range(n_episodes):
                var = int(rng.integers(len(variations)))
                sim.set_task(variations[var])
                sim.reset()
                mw_obs = env._mw_obs()
                frames = [env._frame()]
                states = [env._task.build_state(sim, mw_obs, env._task.native_success(sim, mw_obs))]
                proprios = [np.asarray(mw_obs[:4], dtype=np.float32)]
                actions: list[np.ndarray] = []
                succeeded = False
                for _ in range(max_steps):
                    a = np.asarray(policy.get_action(mw_obs), dtype=np.float32)
                    if action_noise > 0:
                        noise = np.asarray(rng.standard_normal(a.shape), dtype=np.float32)
                        a = a + action_noise * noise
                    a = np.clip(a, -1.0, 1.0)
                    out_step = sim.step(a)
                    mw_obs = np.asarray(out_step[0], dtype=np.float64)
                    info = out_step[4] if len(out_step) == 5 else out_step[3]
                    done = (
                        bool(out_step[2])
                        if len(out_step) == 4
                        else bool(out_step[2] or out_step[3])
                    )
                    success = float(info.get("success", 0.0))
                    actions.append(a)
                    frames.append(env._frame())
                    proprios.append(np.asarray(mw_obs[:4], dtype=np.float32))
                    states.append(env._task.build_state(sim, mw_obs, success))
                    if success > 0:
                        succeeded = True
                        if stop_on_success:
                            break
                    if done:
                        break
                actions.append(
                    np.zeros(env.action_dim, dtype=np.float32)
                )  # outgoing: pad last frame
                n_success += int(succeeded)
                torch.save(
                    torch.from_numpy(np.stack(frames).astype(np.uint8)),
                    out / "obses" / f"episode_{i:03d}.pth",
                )
                states_l.append(np.stack(states).astype(np.float32))
                proprios_l.append(np.stack(proprios).astype(np.float32))
                actions_l.append(np.stack(actions).astype(np.float32))
                seq_lengths.append(len(states))
                ep_success.append(int(succeeded))
                ep_seed.append(seed + i)
                ep_variation.append(var)

            tmax = max(seq_lengths)

            def pad(lst: list[np.ndarray], d: int) -> torch.Tensor:
                arr = np.zeros((len(lst), tmax, d), dtype=np.float32)
                for j, a in enumerate(lst):
                    arr[j, : a.shape[0]] = a
                return torch.from_numpy(arr)

            state_dim = states_l[0].shape[1]
            # exact qpos/qvel widths from the sim; rand_vec is the remaining tail
            nq = int(sim.unwrapped.model.nq)
            nv = int(sim.unwrapped.model.nv)
            torch.save(pad(states_l, state_dim), out / "states.pth")
            torch.save(pad(proprios_l, 4), out / "proprios.pth")
            torch.save(pad(actions_l, env.action_dim), out / "actions.pth")
            torch.save(torch.tensor(seq_lengths, dtype=torch.long), out / "seq_lengths.pth")

            manifest = {
                "env_name": slug(task),
                "task": task,
                "conventions": {
                    "action": "outgoing",
                    "action_dim": int(env.action_dim),
                    "state_dim": int(state_dim),
                    "obs_dim": OBS_DIM,
                    "proprio": "hand4",
                    "control_steps_per_frame": 1,
                    "success_source": "native metaworld info['success'] (carried in state)",
                },
                "state_layout": {
                    "obs": [0, OBS_DIM],
                    "success": [SUCCESS_IDX, SUCCESS_IDX + 1],
                    "mocap": [SUCCESS_IDX + 1, STATE_HEAD],
                    "qpos": [STATE_HEAD, STATE_HEAD + nq],
                    "qvel": [STATE_HEAD + nq, STATE_HEAD + nq + nv],
                    "rand_vec": [STATE_HEAD + nq + nv, state_dim],
                },
                "frame": {
                    "height": image_size,
                    "width": image_size,
                    "encoding": "raw-uint8",
                    "camera": "corner",
                },
                "n_episodes": n_episodes,
                "episode_success": ep_success,
                "episode_seed": ep_seed,
                "episode_variation": ep_variation,
            }
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            convert_staged(
                out,
                final,
                fps=round(1 / float(sim.dt)),  # one sim step (frame_skip physics steps) per frame
                task=task,
                robot_type=slug(task),
                source=f"jepa_agent.data.envs.metaworld.collect: {task}, {n_episodes} scripted "
                f"episodes, seed {seed}, action noise {action_noise}",
            )
            sr = n_success / n_episodes
            print(
                f"[collect] {task}: {n_episodes} eps -> {final}  sr={sr:.2f} state_dim={state_dim}"
            )
            return sr
        finally:
            env.close()
    finally:
        os.close(lock)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, help="MT50 task, e.g. drawer-open-v3")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_episodes", type=int, default=5)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action_noise", type=float, default=0.0)
    ap.add_argument("--no_stop_on_success", action="store_true")
    a = ap.parse_args()
    collect(
        task=a.task,
        out_dir=a.out_dir,
        n_episodes=a.n_episodes,
        image_size=a.image_size,
        max_steps=a.max_steps,
        seed=a.seed,
        action_noise=a.action_noise,
        stop_on_success=not a.no_stop_on_success,
    )


if __name__ == "__main__":
    main()

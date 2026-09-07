"""Meta-World MT50 sim surface for jepa-agent.

A thin plain-class wrapper over a Gymnasium Meta-World v3 ``MT1`` env (any of the 50
tasks in ``metaworld.env_dict.ALL_V3_ENVIRONMENTS``). Exposes the sim contract the
AgentEnv wrapper composes at ``self.env``: ``reset() -> (obs, state)``,
``step(action) -> (obs, reward, done, info)`` with ``info["state"]``, ``render()``,
``seed()``, ``set_init_state()``, ``observation_space``/``action_space``. numpy in/out.
Multi-camera + depth rendering uses the native ``mujoco.Renderer``
(``update_scene(camera=)``).

Ported from InfoJEPA (DINO-WM lineage) and re-typed for jepa-agent (py>=3.12,
gymnasium, mujoco>=3.2).
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, cast

import gymnasium as gym
import numpy as np

ObsDict = dict[str, np.ndarray]

MW_CAMERAS = ("corner", "corner2", "corner3", "corner4", "topview", "behindGripper", "gripperPOV")


class MetaworldEnv:
    """Sim over one Meta-World MT50 task.

    Obs = {"visual": (H,W,3) uint8, "proprio": (proprio_dim,)}; state = concat(qpos, qvel)
    (raw). ``cameras[0]`` is the primary "visual" view; extra cameras are exposed as
    ``visual_<cam>`` and depth (if enabled) as ``depth_<cam>``."""

    def __init__(
        self,
        task_name: str = "drawer-open-v3",
        cameras: tuple[str, ...] | list[str] = ("corner",),
        render_size: int = 224,
        max_steps: int = 200,
        seed: int = 0,
        depth: bool = False,
        proprio_mode: str = "hand4",
        task_split: str = "train",
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import metaworld

        self.task_name = task_name
        self.render_size = render_size
        self.max_steps = max_steps
        self._cameras = list(cameras) if isinstance(cameras, (list, tuple)) else [cameras]
        self._depth = bool(depth)
        self._proprio_mode = proprio_mode
        self._rng = np.random.RandomState(seed)

        self._mt1 = metaworld.MT1(task_name, seed=seed)
        # Typed Any: the concrete Meta-World Sawyer env exposes mujoco handles
        # (.unwrapped.model/.data, set_env_state, _get_obs) beyond the gymnasium.Env API.
        self.env: Any = self._mt1.train_classes[task_name](
            render_mode="rgb_array",
            camera_name=self._cameras[0],
            width=render_size,
            height=render_size,
        )
        # MT1 exposes 50 train goal-variations and NO test split (its ``test_tasks`` is
        # empty), so we hold out a disjoint "test" set from a second MT1 on a separate seed
        # stream. This keeps MT1's fully-observable semantics on both splits -- unlike ML1,
        # which sets ``partially_observable=True`` and would change the observation.
        if task_split == "train":
            split_bench = self._mt1
        elif task_split == "test":
            split_bench = metaworld.MT1(task_name, seed=seed + 10_000)
        else:
            raise ValueError(f"task_split must be 'train' or 'test', got {task_split!r}")
        self._tasks = [t for t in split_bench.train_tasks if t.env_name == task_name]
        self.env.set_task(self._tasks[self._rng.randint(len(self._tasks))])
        self.env.reset()

        self.action_space = self.env.action_space
        self.action_dim = int(cast(Any, self.action_space).shape[0])
        m = cast(Any, self.env).unwrapped.model
        self._nq, self._nv = int(m.nq), int(m.nv)
        self._obs_dim = int(cast(Any, self.env).observation_space.shape[0])
        # state = [MW obs (incl. the task goal at obs[-3:]) | qpos | qvel | native success]
        self.state_dim = self._obs_dim + self._nq + self._nv + 1
        self.proprio_dim = 4 if proprio_mode == "hand4" else self._obs_dim
        self.observation_space = gym.spaces.Dict(
            {
                "visual": gym.spaces.Box(0, 255, (render_size, render_size, 3), np.uint8),
                "proprio": gym.spaces.Box(-np.inf, np.inf, (self.proprio_dim,), np.float32),
            }
        )
        self._init_state: np.ndarray | None = None
        self._t = 0
        self._last_obs: np.ndarray | None = None
        self._mjr: Any = None  # lazily created mujoco.Renderer (typed Any: mujoco imported lazily)

    # -- rendering -----------------------------------------------------------
    def _render_cam(self, cam: str, mode: str = "rgb_array") -> np.ndarray:
        import mujoco

        if self._mjr is None:
            self._mjr = mujoco.Renderer(
                self.env.unwrapped.model, height=self.render_size, width=self.render_size
            )
        # Meta-World's camera renders come out vertically flipped (its own gymnasium
        # ``env.render()`` is byte-identical), so flip rows to an upright image.
        if mode == "depth_array":
            self._mjr.enable_depth_rendering()
            try:
                self._mjr.update_scene(self.env.unwrapped.data, camera=cam)
                out = np.asarray(self._mjr.render())[::-1].copy()
            finally:
                # always restore rgb mode, even if the render raises, so a later
                # rgb call doesn't silently return depth from a stuck renderer.
                self._mjr.disable_depth_rendering()
            return out
        self._mjr.update_scene(self.env.unwrapped.data, camera=cam)
        return np.asarray(self._mjr.render())[::-1].copy()

    def _make_obs(self, mw_obs: np.ndarray) -> ObsDict:
        out: ObsDict = {}
        imgs = {c: np.asarray(self._render_cam(c), dtype=np.uint8) for c in self._cameras}
        out["visual"] = imgs[self._cameras[0]]
        for c in self._cameras[1:]:
            out[f"visual_{c}"] = imgs[c]
        if self._depth:
            for c in self._cameras:
                out[f"depth_{c}"] = np.asarray(self._render_cam(c, "depth_array"), dtype=np.float32)
        out["proprio"] = np.asarray(
            mw_obs[:4] if self._proprio_mode == "hand4" else mw_obs, dtype=np.float32
        )
        return out

    def render(self) -> np.ndarray:
        return self._render_cam(self._cameras[0])

    # -- state / sim ---------------------------------------------------------
    def _build_state(self, mw_obs: np.ndarray, success: float) -> np.ndarray:
        # [MW obs (39-dim, includes the goal at [-3:]) | qpos | qvel | native success flag].
        # Carrying the obs+goal makes eval_state a pure function of state and lets restore
        # rewrite the goal; carrying the flag lets eval_state use Meta-World's own per-task
        # success criterion instead of a raw-state L2 threshold.
        d = self.env.unwrapped.data
        return np.concatenate(
            [
                np.asarray(mw_obs, dtype=np.float32).ravel(),
                np.asarray(d.qpos, dtype=np.float32).ravel(),
                np.asarray(d.qvel, dtype=np.float32).ravel(),
                np.asarray([success], dtype=np.float32),
            ]
        ).astype(np.float32)

    def set_init_state(self, state: np.ndarray | None) -> None:
        self._init_state = None if state is None else np.asarray(state, dtype=np.float64)

    def seed(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.RandomState(int(seed))
            with contextlib.suppress(Exception):
                self.env.unwrapped.seed(int(seed))

    def prepare_for_render(self) -> None:
        pass

    def reset(self) -> tuple[ObsDict, np.ndarray]:
        self._t = 0
        self.env.set_task(self._tasks[self._rng.randint(len(self._tasks))])
        out = self.env.reset()
        mw_obs = out[0] if isinstance(out, tuple) else out
        if self._init_state is not None:
            o = self._obs_dim
            qpos = self._init_state[o : o + self._nq]
            qvel = self._init_state[o + self._nq : o + self._nq + self._nv]
            self.env.unwrapped.set_env_state((np.asarray(qpos), np.asarray(qvel)))
            # set_env_state restores only qpos/qvel; the task goal (_target_pos) would
            # otherwise keep this reset's random draw, so write it back from the stored
            # obs goal slice (obs[-3:]) to keep success/reward consistent with the demo.
            self.env.unwrapped._target_pos = np.asarray(
                self._init_state[o - 3 : o], dtype=np.float64
            )
            mw_obs = self.env.unwrapped._get_obs()
        self._last_obs = mw_obs
        return self._make_obs(mw_obs), self._build_state(mw_obs, 0.0)

    def step(self, action: np.ndarray) -> tuple[ObsDict, float, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        out = self.env.step(action)
        if len(out) == 5:
            mw_obs, reward, terminated, truncated, info = out
            done = bool(terminated or truncated)
        else:
            mw_obs, reward, done, info = out
        self._t += 1
        self._last_obs = mw_obs
        obs = self._make_obs(mw_obs)
        state = self._build_state(mw_obs, float(info.get("success", 0.0)))
        done = bool(done or self._t >= self.max_steps)
        info = dict(info)
        info["state"] = state
        return obs, float(reward), done, info

    def close(self) -> None:
        # free the lazily-created renderer's GL context before the env.
        if self._mjr is not None:
            with contextlib.suppress(Exception):
                self._mjr.close()
            self._mjr = None
        with contextlib.suppress(Exception):
            self.env.close()

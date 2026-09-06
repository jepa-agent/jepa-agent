"""OGBench point-maze AgentEnv.

Composes an OGBench MuJoCo point-maze behind :class:`BaseEnvWrapper`. Frames come
from the maze's top-down ``rgb_array`` render; the state vector, restore, goal
derivation, and success criterion live on the task object
(:class:`jepa_agent.envs.ogbench.state.OGBenchPointMazeTask`).

The sim is built lazily on first use (``eval_state`` is a pure function, so reward
callbacks in dataloader workers never boot MuJoCo). Each mmbench2 frame is one
wrapper step = ``action_repeat`` env steps (4 for point mazes); the recorded
observation's velocity block is the last env step's displacement, so the wrapper
tracks the agent xy across the repeat to reproduce it. Restore reads the agent and
goal xy from the state, sets the goal marker, and zeroes velocity — mid-episode
states replay from rest, matching the dataset convention (episodes start at rest).

Proprioception is a zero placeholder: OGBench mazes have none, and the world
models ablate it (``proprio_encoder: none``).
"""

import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict
from jepa_agent.envs.ogbench.state import TASKS, OGBenchPointMazeTask


class OGBenchAgentEnv(BaseEnvWrapper):
    """AgentEnv over one OGBench point-maze (CPU MuJoCo, single scene)."""

    SUPPORTED_SHIFT_AXES = frozenset()

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        action_repeat: int = 4,
        max_episode_steps: int = 1000,
        shift: Any = None,
    ) -> None:
        super().__init__(shift)
        if task not in TASKS:
            raise ValueError(f"Unknown OGBench task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self._task: OGBenchPointMazeTask = TASKS[task]
        self.image_size = int(image_size)
        # mmbench2 applies each action for 4 point-maze control steps (T=101 =
        # the 400-step budget / 4, plus the reset frame); one wrapper step is one
        # dataset frame.
        self.action_repeat = int(action_repeat)
        self.max_episode_steps = int(max_episode_steps)
        self.action_dim = self._task.action_dim
        self._env: Any = None

    # -- sim construction (lazy) ------------------------------------------------

    @property
    def env(self) -> Any:
        if self._env is None:
            # osmesa: software render; a safe default on headless nodes without a
            # working EGL. setdefault leaves an explicit MUJOCO_GL (e.g. egl) alone.
            os.environ.setdefault("MUJOCO_GL", "osmesa")
            import gymnasium

            import jepa_agent.envs.ogbench.tasks  # noqa: F401  (registers the maze ids)

            # ob_type="states": cheap qpos obs, and set_goal only moves the
            # visible target marker in this mode (used by restore).
            self._env = gymnasium.make(
                self._task.env_id,
                render_mode="rgb_array",
                ob_type="states",
                width=self.image_size,
                height=self.image_size,
                max_episode_steps=self.max_episode_steps,
            )
        return self._env

    @property
    def _base(self) -> Any:
        return self.env.unwrapped

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    # -- observations -----------------------------------------------------------

    def _frame(self) -> np.ndarray:
        frame = np.asarray(self._base.render()).astype(np.uint8)
        if frame.shape[:2] != (self.image_size, self.image_size):
            from PIL import Image

            frame = np.asarray(
                Image.fromarray(frame).resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR
                )
            )
        return frame

    def _obs_dict(self) -> ObsDict:
        return {"visual": self._frame(), "proprio": np.zeros(1, dtype=np.float32)}

    # -- AgentEnv surface ---------------------------------------------------------

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        self.env.reset(seed=int(seed))
        init = self._task.build_state(self._base)
        return init, self._task.goal_from_init(init)

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.reset(seed=int(seed))
        self._task.restore(self._base, np.asarray(init_state))
        return self._obs_dict(), self._task.build_state(self._base)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.task} expects actions (T, {self.action_dim}), got {actions.shape}"
            )
        frames, proprios, rewards, dones, states = [], [], [], [], []
        for action in actions:
            reward_sum, done, prev_xy = 0.0, False, None
            for _ in range(self.action_repeat):
                prev_xy = np.asarray(self._base.get_xy(), dtype=np.float64)  # before this env step
                _obs, reward, terminated, truncated, _info = self.env.step(action)
                reward_sum += float(np.asarray(reward))
                done = done or bool(terminated) or bool(truncated)
            frames.append(self._frame())
            proprios.append(np.zeros(1, dtype=np.float32))
            rewards.append(reward_sum)
            dones.append(done)
            states.append(self._task.build_state(self._base, prev_xy))
        obses: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        infos = {"state": np.stack(states)}
        return obses, np.asarray(rewards), np.asarray(dones), infos

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        return self._task.eval(np.asarray(goal_state), np.asarray(cur_state))

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        if env_info:
            raise NotImplementedError(
                f"{type(self).__name__} has no updatable parameters; got {sorted(env_info)}"
            )

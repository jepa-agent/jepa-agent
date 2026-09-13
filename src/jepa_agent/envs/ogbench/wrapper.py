"""OGBench AgentEnv (point-maze and cube).

Composes an OGBench MuJoCo env behind :class:`~jepa_agent.envs.core.AgentEnv`. Everything that
differs between families — how the sim is built, the state vector, restore, goal
derivation, success, per-substep tracking, and proprioception — lives on the task
object (:class:`jepa_agent.envs.ogbench.state.OGBenchTask`), so this wrapper never
branches on which env it is.

The sim is built lazily on first use (``evaluate`` is a pure function, so reward
callbacks in dataloader workers never boot MuJoCo). Each stored frame is one
wrapper step = ``task.action_repeat`` env steps (4 for point mazes, 1 for cube);
the task's ``pre_substep`` captures whatever it needs across the repeat (the point
maze's velocity is the last env step's displacement). Restore writes the recorded
state back into the sim; mid-episode states replay from that state.

Proprioception comes from the task (a zero placeholder for point mazes, the arm's
19-dim vector for cube); the world models ablate it when absent.
"""

import os
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict
from jepa_agent.envs.ogbench.state import TASKS, OGBenchTask


class OGBenchAgentEnv(AgentEnv):
    """AgentEnv over one OGBench env (CPU/GPU MuJoCo, single scene). No
    per-episode knobs: ``reset`` takes none, and a task source that hands some
    over fails loudly."""

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        action_repeat: int | None = None,
        max_episode_steps: int = 1000,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown OGBench task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self._task: OGBenchTask = TASKS[task]
        self.image_size = int(image_size)
        # One wrapper step is one dataset frame; the task fixes how many env steps
        # that is (mmbench2 point mazes: 4; cube: 1). A config may still override.
        self.action_repeat = (
            self._task.action_repeat if action_repeat is None else int(action_repeat)
        )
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
            self._env = self._task.make_env(self.image_size, self.max_episode_steps)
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
        return {"visual": self._frame(), "proprio": self._task.read_proprio(self._base)}

    # -- AgentEnv surface ---------------------------------------------------------

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """The env's own reset distribution under ``seed``."""
        self.env.reset(seed=int(seed))
        return self._task.build_state(self._base)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """The task's goal for an episode starting at ``start_state`` (the goal the
        env drew for that start lives in the state, so no further draw)."""
        return self._task.goal_from_init(np.asarray(start_state))

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.reset(seed=int(seed))
        self._task.restore(self._base, np.asarray(state))
        return self._obs_dict(), self._task.build_state(self._base)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.task} expects actions (T, {self.action_dim}), got {actions.shape}"
            )
        frames, proprios, states = [], [], []
        for action in actions:
            ctx = None
            for _ in range(self.action_repeat):
                ctx = self._task.pre_substep(self._base)  # before this env step
                self.env.step(action)
            frames.append(self._frame())
            proprios.append(self._task.read_proprio(self._base))
            states.append(self._task.build_state(self._base, ctx))
        obses: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        return obses, np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        return self._task.eval(np.asarray(task), np.asarray(state))

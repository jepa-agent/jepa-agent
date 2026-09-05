"""ManiSkill3 tabletop AgentEnv.

Composes a ManiSkill3 (SAPIEN) sim behind :class:`BaseEnvWrapper`. Frames come
from the task's human render camera (``render_rgb_array``, ``obs_mode="none"``);
the state vector, restore, goal derivation, and success criterion all live on the
task object (:class:`jepa_agent.envs.maniskill.state.ManiSkillTask`), so this
wrapper holds only the sim lifecycle and the AgentEnv surface — no per-task
branching. Add a task by adding a :class:`ManiSkillTask` subclass, not by editing
this file.

The sim is constructed lazily on first use: ``eval_state`` is a pure function,
so reward callbacks in dataloader workers never boot SAPIEN or need Vulkan.

Restore semantics: ``_prepare`` resets the sim, then the task overwrites robot
qpos/qvel and object/goal poses from the state vector, zeroing object velocities.
Object velocities are not part of the observation, so mid-episode states replay
with objects momentarily at rest — an approximation shared with the dataset's own
convention (episodes start at rest).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict
from jepa_agent.envs.maniskill.state import TASKS, ManiSkillTask, _np


class ManiSkillAgentEnv(BaseEnvWrapper):
    """AgentEnv over one ManiSkill3 tabletop task (CPU sim, single scene)."""

    SUPPORTED_SHIFT_AXES = frozenset()

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        action_repeat: int = 2,
        max_episode_steps: int = 1000,
        shift: Any = None,
    ) -> None:
        super().__init__(shift)
        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self._task: ManiSkillTask = TASKS[task]
        self.image_size = int(image_size)
        # The mmbench2 collections apply each action for 2 control steps (26
        # frames = the 50-step budget / 2); one wrapper step = one dataset
        # frame. Verified by exact replay: dataset actions reproduce the
        # recorded qpos bitwise at repeat 2 (and diverge ~0.1 rad at 1).
        self.action_repeat = int(action_repeat)
        # Planning episodes outrun the task's 50-step RL budget; override it.
        self.max_episode_steps = int(max_episode_steps)
        self.action_dim = self._task.action_dim
        self._env: Any = None

    # -- sim construction (lazy) ------------------------------------------------

    @property
    def env(self) -> Any:
        if self._env is None:
            import gymnasium
            import mani_skill.envs  # noqa: F401  (registers the task ids)

            import jepa_agent.envs.maniskill.tasks  # noqa: F401  (registers Reach-v1)

            # Frames come from the human render camera (side view, goal sites
            # visible) — the mmbench2 collections were rendered this way, and
            # sensor captures would hide the goal markers the models train on.
            self._env = gymnasium.make(
                self._task.env_id,
                obs_mode="none",
                control_mode=self._task.control_mode,
                render_mode="rgb_array",
                human_render_camera_configs=dict(width=self.image_size, height=self.image_size),
                sim_backend="cpu",
                max_episode_steps=self.max_episode_steps,
            )
            if self._task.model_id is not None:
                # PickSingleYCB-v1 samples its object at (re)configuration; pin
                # the collection's model and rebuild the scene once.
                self._env.unwrapped.all_model_ids = [self._task.model_id]
                self._env.reset(options=dict(reconfigure=True))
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
        return _np(self._base.render_rgb_array()).astype(np.uint8)

    def _obs_dict(self) -> ObsDict:
        # Proprio mirrors the dataset convention: a zero placeholder (ablated in models).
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
            reward_sum, done = 0.0, False
            for _ in range(self.action_repeat):
                _obs, reward, terminated, truncated, _info = self.env.step(action)
                reward_sum += float(_np(reward))
                done = done or bool(_np(terminated)) or bool(_np(truncated))
            frames.append(self._frame())
            proprios.append(np.zeros(1, dtype=np.float32))
            rewards.append(reward_sum)
            dones.append(done)
            states.append(self._task.build_state(self._base))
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

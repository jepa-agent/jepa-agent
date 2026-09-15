"""Meta-World MT50 AgentEnv.

Composes a Gymnasium Meta-World v3 ``MT1`` sim (any of the 50 tasks) behind
:class:`~jepa_agent.envs.core.AgentEnv`. The state vector, restore, goal derivation, and
success criterion live on :class:`~jepa_agent.envs.metaworld.state.MetaworldTask`, so this
wrapper holds only the sim lifecycle, corner-camera rendering, and the AgentEnv surface —
no per-task branching. Add a task by adding a name to ``MT50_TASKS`` / registering it, not
by editing this file.

The sim is built lazily on first use, so ``evaluate`` (a pure function on the task) runs in
dataloader workers without booting MuJoCo/EGL. numpy in, numpy out. MuJoCo + EGL in a
subprocess is fragile, so this env is ``SyncVectorAgentEnv`` only (no gymnasium surface).
"""

import os
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict
from jepa_agent.envs.metaworld.state import OBS_DIM, TASKS, MetaworldTask


class MetaworldAgentEnv(AgentEnv):
    """AgentEnv over one Meta-World MT50 task (single MuJoCo scene, corner camera)."""

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        camera: str = "corner",
        max_episode_steps: int = 200,
        seed: int = 0,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown Meta-World env '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self._task: MetaworldTask = TASKS[task]
        self.task_name = self._task.task_name
        self.image_size = int(image_size)
        self.camera = str(camera)
        self.max_episode_steps = int(max_episode_steps)
        self._seed = int(seed)
        self._env: Any = None
        self._tasks: list[Any] = []
        self.action_dim = 4  # Meta-World Sawyer action space is 4-D for all tasks

    # -- sim construction (lazy) -------------------------------------------------------

    @property
    def env(self) -> Any:
        if self._env is None:
            os.environ.setdefault("MUJOCO_GL", "egl")
            import metaworld

            mt1 = metaworld.MT1(self.task_name, seed=self._seed)
            self._env = mt1.train_classes[self.task_name](
                render_mode="rgb_array",
                camera_name=self.camera,
                width=self.image_size,
                height=self.image_size,
            )
            self._tasks = [t for t in mt1.train_tasks if t.env_name == self.task_name]
            self._env.set_task(self._tasks[0])
            self._env.reset()
            self.action_dim = int(self._env.action_space.shape[0])
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()  # also closes the env's MujocoRenderer / EGL context
            self._env = None

    # -- rendering / observations ------------------------------------------------------

    def _frame(self) -> np.ndarray:
        # Render through the env's own MujocoRenderer (built at construction with the corner
        # camera + image_size) rather than a second `mujoco.Renderer`: a separate renderer is
        # a second EGL context per env, and stacking those across many envs in one process
        # segfaults MuJoCo's EGL backend. Meta-World's camera comes out vertically flipped;
        # flip rows upright.
        return np.asarray(self.env.render())[::-1].copy().astype(np.uint8)

    def _obs_dict(self, mw_obs: np.ndarray) -> ObsDict:
        # proprio = the 4-D hand state (xyz + gripper); the visual stream carries the rest.
        return {
            "visual": self._frame(),
            "proprio": np.asarray(mw_obs[:4], dtype=np.float32),
        }

    def _mw_obs(self) -> np.ndarray:
        return np.asarray(self.env.unwrapped._get_obs(), dtype=np.float64)

    # -- AgentEnv surface --------------------------------------------------------------

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """A start state from Meta-World's own episode init for one goal variation."""
        rng = np.random.RandomState(int(seed))
        self.env.set_task(self._tasks[rng.randint(len(self._tasks))])
        self.env.reset()
        mw_obs = self._mw_obs()
        return self._task.build_state(self.env, mw_obs, self._task.native_success(self.env, mw_obs))

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """Not supported: Meta-World goals come from dataset segments (``task_source=dset`` /
        ``dset_final``), not synthesized from a start state — a synthetic goal's ``qpos`` would
        still hold the object's start pose, so the rendered goal image would be wrong. Raises
        (via the task), like the OGBench cube; use ``dset_final`` as the goal source."""
        return self._task.goal_from_init(np.asarray(start_state))

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        # ``restore`` reproduces the recorded scene (task variation, goal, mocap) from the
        # state itself, so ``seed`` is unused here (kept for the AgentEnv contract). Success
        # is recomputed via the task's native criterion (a restored success state must not
        # read back as a failure).
        self._task.restore(self.env, np.asarray(state))
        mw_obs = self._mw_obs()
        success = self._task.native_success(self.env, mw_obs)
        return self._obs_dict(mw_obs), self._task.build_state(self.env, mw_obs, success)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.task} expects actions (T, {self.action_dim}), got {actions.shape}"
            )
        frames, proprios, states = [], [], []
        for action in actions:
            out = self.env.step(np.clip(action, -1.0, 1.0))
            mw_obs = np.asarray(out[0], dtype=np.float64)
            info = out[4] if len(out) == 5 else out[3]
            obs = self._obs_dict(mw_obs)
            frames.append(obs["visual"])
            proprios.append(obs["proprio"])
            states.append(self._task.build_state(self.env, mw_obs, float(info.get("success", 0.0))))
        obses: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        return obses, np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal = np.asarray(task, dtype=np.float64)
        if goal.shape[-1] < OBS_DIM:
            raise ValueError(f"goal state too short: {goal.shape}")
        return self._task.eval(goal, np.asarray(state, dtype=np.float64))

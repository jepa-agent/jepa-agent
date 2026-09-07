"""MetaworldAgentEnv: the AgentEnv surface over the Meta-World MT50 sim.

Any of the 50 MT50 tasks (``task_name``). No gymnasium surface -> ``SyncVectorAgentEnv``
only (mujoco+egl in subprocess is fragile). Success is a generic full-state L2 threshold
on the raw state (``docs/envs/metaworld.md``); Meta-World's per-step task success is
separately available in the env's step info but is not a pure function of
(goal_state, cur_state), so goal-reaching uses state distance.
"""

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.metaworld.env import MetaworldEnv
from jepa_agent.envs.shifts import ShiftSpec

# Fixed layout of the 39-dim Meta-World obs carried at the head of the state vector.
_OBJ = slice(4, 7)  # object 1 xyz
_GOAL = slice(36, 39)  # task goal xyz (present because MT1 is fully observable)


class MetaworldAgentEnv(BaseEnvWrapper):
    SUPPORTED_SHIFT_AXES: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        shift: ShiftSpec | None = None,
        task_name: str = "drawer-open-v3",
        cameras: tuple[str, ...] | list[str] = ("corner",),
        render_size: int = 224,
        max_steps: int = 200,
        proprio_mode: str = "hand4",
        task_split: str = "train",
        seed: int = 0,
    ) -> None:
        super().__init__(shift=shift)
        self.env = MetaworldEnv(
            task_name=task_name,
            cameras=cameras,
            render_size=render_size,
            max_steps=max_steps,
            seed=seed,
            proprio_mode=proprio_mode,
            task_split=task_split,
        )
        self.action_dim = self.env.action_dim
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        # Primary path is goal_source=dset (goal = a demo's final state). This two-reset fallback
        # supports goal_source=random_state.
        self.env.seed(int(seed))
        self.env.set_init_state(None)
        _, s0 = self.env.reset()
        _, sg = self.env.reset()
        return np.asarray(s0), np.asarray(sg)

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.prepare_for_render()
        self.env.seed(seed)
        self.env.set_init_state(init_state)
        obs, state = self.env.reset()
        return dict(obs), np.asarray(state)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        obses, rewards, dones, states = [], [], [], []
        for action in np.asarray(actions):
            obs, reward, done, info = self.env.step(action)
            obses.append(dict(obs))
            rewards.append(reward)
            dones.append(done)
            states.append(np.asarray(info["state"]))
        return (
            stack_obs_dicts(obses),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(dones, dtype=bool),
            {"state": np.stack(states)},
        )

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        # Success is Meta-World's own per-task criterion, carried as the last state dim
        # (the sim's info["success"] at that step) -- an environment-space test (e.g.
        # "the drawer is at the open position"), not a raw-state L2 match. The continuous
        # object->goal distance is a "how far from the goal" diagnostic (meaningful for the
        # object-manipulation tasks; `success` stays authoritative for reach-type tasks).
        cur = np.asarray(cur_state, dtype=np.float64)
        success = bool(cur[-1] > 0.5)
        obj_to_goal = float(np.linalg.norm(cur[_OBJ] - cur[_GOAL]))
        return EvalResult(success=success, metrics={"obj_to_goal": obj_to_goal})

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        pass  # no per-sample env parameters

    def close(self) -> None:
        self.env.close()

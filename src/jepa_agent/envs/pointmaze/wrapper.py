"""PointMazeAgentEnv: the AgentEnv surface over the mujoco point maze.

``maze`` is a preset name or a raw maze-spec string (the layout knob);
``density_scale`` and ``damping_scale`` scale geom density and joint damping at
MJCF build time (the dynamics knobs). No gymnasium surface ->
``SyncVectorAgentEnv`` only.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pointmaze.env import (
    MAZE_SPECS,
    STATE_RANGES,
    U_MAZE,
    U_MAZE_EVAL,
    PointMazeEnv,
)

SUCCESS_DIST = 0.5


class PointMazeAgentEnv(AgentEnv):
    def __init__(
        self,
        maze: str = "u_maze",
        reward_type: str = "sparse",
        reset_target: bool = False,
        with_target: bool = False,
        render_size: int = 224,
        density_scale: float = 1.0,
        damping_scale: float = 1.0,
    ) -> None:
        self._goal_state: np.ndarray | None = None
        maze_spec = MAZE_SPECS.get(maze, maze)  # preset name or a raw spec string
        self.env = PointMazeEnv(
            maze_spec=maze_spec,
            reward_type=reward_type,
            reset_target=reset_target,
            with_target=with_target,
            render_size=render_size,
            density_scale=density_scale,
            damping_scale=damping_scale,
        )
        self.action_dim = self.env.action_dim

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rs = np.random.RandomState(seed)
        env = self.env

        if env.str_maze_spec in (U_MAZE, U_MAZE_EVAL):

            def generate_state_umaze() -> np.ndarray:
                valid = False
                x = y = 0.0
                while not valid:
                    x = rs.uniform(0.5, 3.1)
                    y = rs.uniform(0.5, 3.1)
                    valid = ((0.5 <= x <= 1.1 or 2.5 <= x <= 3.1) and (0.5 <= y <= 3.1)) or (
                        (1.1 < x < 2.5) and (2.5 <= y <= 3.1)
                    )
                return np.array(
                    [
                        x,
                        y,
                        rs.uniform(low=STATE_RANGES[2][0], high=STATE_RANGES[2][1]),
                        rs.uniform(low=STATE_RANGES[3][0], high=STATE_RANGES[3][1]),
                    ]
                )

            return generate_state_umaze(), generate_state_umaze()

        def sample_location(exclude=None) -> np.ndarray:
            locations = env.empty_and_goal_locations
            loc = locations[rs.randint(len(locations))]
            if exclude is not None and tuple(loc) == tuple(exclude):
                loc = locations[rs.randint(len(locations))]
            return np.array(loc)

        init_loc = sample_location()
        goal_loc = sample_location(exclude=init_loc)

        def loc_to_state(loc_xy: np.ndarray) -> np.ndarray:
            qpos = loc_xy + rs.uniform(low=-0.25, high=0.25, size=2)
            qvel = np.array(
                [
                    rs.uniform(low=STATE_RANGES[2][0], high=STATE_RANGES[2][1]),
                    rs.uniform(low=STATE_RANGES[3][0], high=STATE_RANGES[3][1]),
                ]
            )
            return np.concatenate([qpos, qvel], axis=0)

        return loc_to_state(init_loc), loc_to_state(goal_loc)

    def bind_goal(self, goal_state: np.ndarray) -> None:
        self._goal_state = np.asarray(goal_state, dtype=np.float64)

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.prepare_for_render()
        self.env.seed(seed)
        self.env.set_init_state(state)
        obs, state = self.env.reset()
        return dict(obs), np.asarray(state)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in np.asarray(actions):
            obs, _reward, _done, info = self.env.step(action)
            obses.append(dict(obs))
            states.append(np.asarray(info["state"]))
        return stack_obs_dicts(obses), np.stack(states)

    def evaluate(self, state: np.ndarray) -> EvalResult:
        if self._goal_state is None:
            raise RuntimeError(f"{type(self).__name__}: bind_goal() before evaluate()")
        goal_state, cur_state = self._goal_state, np.asarray(state, dtype=np.float64)
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < SUCCESS_DIST)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        pass  # point maze has no per-sample env parameters

    def close(self) -> None:
        self.env.close()

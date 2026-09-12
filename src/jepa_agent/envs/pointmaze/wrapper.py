"""PointMazeAgentEnv: the AgentEnv surface over the mujoco point maze.

``maze`` is a preset name or a raw maze-spec string (the layout knob);
``density_scale`` and ``damping_scale`` scale geom density and joint damping at
MJCF build time (the dynamics knobs). No gymnasium surface ->
``SyncVectorAgentEnv`` only.
"""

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
from jepa_agent.modalities import Modality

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

    # -- random task distribution -------------------------------------------------
    # Both samplers walk the same RandomState(seed) stream the legacy pair sampler
    # used (start draws first, then goal draws), so (sample_random_start_state(seed),
    # sample_random_goal_state(seed, that start)) is the legacy (init, goal) pair.

    def _umaze_state(self, rs: np.random.RandomState) -> np.ndarray:
        valid = False
        x = y = 0.0
        while not valid:
            x = rs.uniform(0.5, 3.1)
            y = rs.uniform(0.5, 3.1)
            valid = ((0.5 <= x <= 1.1 or 2.5 <= x <= 3.1) and (0.5 <= y <= 3.1)) or (
                (1.1 < x < 2.5) and (2.5 <= y <= 3.1)
            )
        return np.array([x, y, *self._random_velocity(rs)])

    @staticmethod
    def _random_velocity(rs: np.random.RandomState) -> list[float]:
        return [
            rs.uniform(low=STATE_RANGES[2][0], high=STATE_RANGES[2][1]),
            rs.uniform(low=STATE_RANGES[3][0], high=STATE_RANGES[3][1]),
        ]

    def _cell(self, rs: np.random.RandomState, exclude: tuple[float, ...] | None) -> np.ndarray:
        locations = self.env.empty_and_goal_locations
        loc = locations[rs.randint(len(locations))]
        if exclude is not None and tuple(map(float, loc)) == exclude:
            loc = locations[rs.randint(len(locations))]
        return np.array(loc)

    def _cell_state(self, rs: np.random.RandomState, cell: np.ndarray) -> np.ndarray:
        qpos = cell + rs.uniform(low=-0.25, high=0.25, size=2)
        return np.concatenate([qpos, self._random_velocity(rs)], axis=0)

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """U-maze: a uniform position in the corridor; other mazes: a random empty
        cell with +-0.25 jitter. Velocities uniform over the state ranges."""
        rs = np.random.RandomState(seed)
        if self.env.str_maze_spec in (U_MAZE, U_MAZE_EVAL):
            return self._umaze_state(rs)
        start_cell = self._cell(rs, exclude=None)
        self._cell(rs, exclude=tuple(map(float, start_cell)))  # the goal's cell draw
        return self._cell_state(rs, start_cell)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """U-maze: an independent corridor position; other mazes: a random empty
        cell other than the start's."""
        rs = np.random.RandomState(seed)
        if self.env.str_maze_spec in (U_MAZE, U_MAZE_EVAL):
            self._umaze_state(rs)  # the start's draw
            return self._umaze_state(rs)
        start_cell = self._cell(rs, exclude=None)  # the start's cell draw
        goal_cell = self._cell(rs, exclude=tuple(map(float, np.round(start_state[:2]))))
        self._cell_state(rs, start_cell)  # the start's jitter + velocity draws
        return self._cell_state(rs, goal_cell)

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.prepare_for_render()
        self.env.seed(seed)
        self.env.set_init_state(state)
        obs, state = self.env.reset()
        return {Modality(key): value for key, value in obs.items()}, np.asarray(state)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in np.asarray(actions):
            obs, _reward, _done, info = self.env.step(action)
            obses.append({Modality(key): value for key, value in obs.items()})
            states.append(np.asarray(info["state"]))
        return stack_obs_dicts(obses), np.stack(states)

    def evaluate(self, state: np.ndarray, goal: Any) -> EvalResult:
        if goal is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal_state = np.asarray(goal, dtype=np.float64)
        cur_state = np.asarray(state, dtype=np.float64)
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < SUCCESS_DIST)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def close(self) -> None:
        self.env.close()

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
    ActionMode,
    PointMazeEnv,
    View,
    WallStyle,
)

SUCCESS_DIST = 0.5


class PointMazeAgentEnv(AgentEnv):
    """Goal-state evaluator with optional egocentric heading tolerance in radians.

    ``success_heading_tol=None`` keeps position-only success. Otherwise both
    position and wrapped heading (state column 4) must reach the goal pose.
    Egocentric evaluations always emit heading and pose diagnostics, regardless
    of the configured tolerance. Simulator rewards remain position-based.
    """

    def __init__(
        self,
        maze: str = "u_maze",
        reward_type: str = "sparse",
        reset_target: bool = False,
        with_target: bool = False,
        render_size: int = 224,
        density_scale: float = 1.0,
        damping_scale: float | None = None,
        view: View = "topdown",
        wall_style: WallStyle = "uniform",
        wall_seed: int = 0,
        heading_alpha: float = 0.2,
        ego_fovy: float = 120.0,
        ego_cam_height: float = 0.3,
        n_landmarks: int | None = None,
        action_mode: ActionMode | None = None,
        max_turn: float = np.pi / 10,
        lateral_damping: float | None = None,
        agent_radius: float | None = None,
        ego_cam_back: float | None = None,
        maze_scale: float = 1.0,
        forward_only: bool | None = None,
        motor_gear: float | None = None,
        max_speed: float | None = None,
        wall_friction: float | None = None,
        success_radius: float | None = None,
        success_heading_tol: float | None = None,
    ) -> None:
        action_mode = action_mode or ("unicycle" if view == "egocentric" else "world")
        if success_heading_tol is not None:
            if view != "egocentric":
                raise ValueError("success_heading_tol requires view=egocentric")
            if not np.isfinite(success_heading_tol) or success_heading_tol < 0:
                raise ValueError("success_heading_tol must be nonnegative and finite")
        self.success_heading_tol = success_heading_tol
        maze_spec = MAZE_SPECS.get(maze, maze)  # preset name or a raw spec string
        self.env = PointMazeEnv(
            maze_spec=maze_spec,
            reward_type=reward_type,
            reset_target=reset_target,
            with_target=with_target,
            render_size=render_size,
            density_scale=density_scale,
            damping_scale=damping_scale,
            view=view,
            wall_style=wall_style,
            wall_seed=wall_seed,
            heading_alpha=heading_alpha,
            ego_fovy=ego_fovy,
            ego_cam_height=ego_cam_height,
            n_landmarks=n_landmarks,
            action_mode=action_mode,
            max_turn=max_turn,
            lateral_damping=lateral_damping,
            agent_radius=agent_radius,
            ego_cam_back=ego_cam_back,
            maze_scale=maze_scale,
            forward_only=forward_only,
            motor_gear=motor_gear,
            max_speed=max_speed,
            wall_friction=wall_friction,
            success_radius=success_radius,
        )
        self.action_dim = self.env.action_dim
        self.action_low, self.action_high = self.env.action_low, self.env.action_high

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
        xy = self.env.clear_sampled_position(np.array([x, y]), rs)
        return self._view_state(np.array([*xy, *self._random_velocity(rs)]))

    def _view_state(self, state: np.ndarray) -> np.ndarray:
        if self.env.view == "egocentric":
            if self.env.action_mode == "unicycle":
                heading = np.arctan2(state[3], state[2])
                return np.r_[state, heading, np.cos(heading), np.sin(heading)]
            return np.r_[state, np.arctan2(state[3], state[2]), state[2:4]]
        return state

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
        qpos = self.env.clear_sampled_position(qpos, rs)
        return self._view_state(np.concatenate([qpos, self._random_velocity(rs)], axis=0))

    def _ego_state(self, rs):
        xy = self.env.geometry.sample(rs)
        heading = rs.uniform(-np.pi, np.pi)
        tail = [np.cos(heading), np.sin(heading)] if self.env.action_mode == "unicycle" else [0, 0]
        return np.r_[xy, 0.0, 0.0, heading, tail]

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """U-maze: a uniform position in the corridor; other mazes: a random empty
        cell with +-0.25 jitter. Velocities uniform over the state ranges."""
        rs = np.random.RandomState(seed)
        if self.env.view == "egocentric":
            return self._ego_state(rs)
        if self.env.str_maze_spec in (U_MAZE, U_MAZE_EVAL):
            return self._umaze_state(rs)
        start_cell = self._cell(rs, exclude=None)
        self._cell(rs, exclude=tuple(map(float, start_cell)))  # the goal's cell draw
        return self._cell_state(rs, start_cell)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """U-maze: an independent corridor position; other mazes: a random empty
        cell other than the start's."""
        rs = np.random.RandomState(seed)
        if self.env.view == "egocentric":
            self._ego_state(rs)
            return self._ego_state(rs)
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
        return dict(obs), np.asarray(state)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in np.asarray(actions):
            obs, _reward, _done, info = self.env.step(action)
            obses.append(dict(obs))
            states.append(np.asarray(info["state"]))
        return stack_obs_dicts(obses), np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal_state = np.asarray(task, dtype=np.float64)
        cur_state = np.asarray(state, dtype=np.float64)
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < self.env.success_radius)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        metrics = {"state_dist": state_dist}
        if self.env.view == "egocentric":
            delta = cur_state[4] - goal_state[4]
            heading_error = float(abs((delta + np.pi) % (2 * np.pi) - np.pi))
            metrics.update(
                heading_error=heading_error,
                position_success=float(success),
                strict_position_success=float(np.linalg.norm(goal_state[:2] - cur_state[:2]) < 0.5),
                pose_success_30deg=float(success and heading_error <= np.pi / 6),
            )
            if self.success_heading_tol is not None:
                success = success and heading_error <= self.success_heading_tol
        return EvalResult(success=success, metrics=metrics)

    def close(self) -> None:
        self.env.close()

"""PointMazeAgentEnv: the AgentEnv surface over the mujoco point maze.

``maze`` is a preset name or a raw maze-spec string (the layout knob);
``density_scale`` and ``damping_scale`` scale geom density and joint damping at
MJCF build time (the dynamics knobs); ``task_velocity`` sets whether random
start and goal states carry a random velocity (``random``, the DINO-WM
convention) or none (``zero``). ``view="egocentric"`` mounts a first-person
camera (see ``PointMazeEnv``). No gymnasium surface -> ``SyncVectorAgentEnv``
only.
"""

from functools import cached_property
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pointmaze.env import (
    MAZE_SPECS,
    STATE_RANGES,
    WALL,
    ActionMode,
    PointMazeEnv,
    View,
    WallStyle,
)

SUCCESS_DIST = 0.5
TASK_WALL_MARGIN = 0.1
"""Random tasks keep the particle (radius 0.1) at least this far from every wall face."""
# The MJCF puts the particle body at (1.2, 1.2) and wall cubes at index + 1, so
# the particle's qpos for maze cell (i, j) is centred at (i - 0.2, j - 0.2).
QPOS_CELL_OFFSET = 0.2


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
        task_velocity: str = "random",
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
        if task_velocity not in ("random", "zero"):
            raise ValueError(f"task_velocity must be 'random' or 'zero', got {task_velocity!r}")
        self.task_velocity = task_velocity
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
    # One sampler for every maze: a position uniform over the free space at least
    # TASK_WALL_MARGIN from every wall face (the particle's radius), so a start
    # never begins inside a wall and a goal is never unreachable. Starts and
    # goals are independent draws from RandomState(seed), the start first.

    def _free_state(self, rs: np.random.RandomState) -> np.ndarray:
        free, walls = self._free_boxes, self._wall_boxes
        low, high = free[:, :2].min(axis=0), free[:, 2:].max(axis=0)
        while True:
            xy = rs.uniform(low, high)
            if not self._in_free_space(xy):
                continue
            dx = np.maximum(np.maximum(walls[:, 0] - xy[0], xy[0] - walls[:, 2]), 0.0)
            dy = np.maximum(np.maximum(walls[:, 1] - xy[1], xy[1] - walls[:, 3]), 0.0)
            if np.min(np.hypot(dx, dy)) >= TASK_WALL_MARGIN:
                break
        return np.concatenate([xy, self._velocity(rs)], axis=0)

    def _velocity(self, rs: np.random.RandomState) -> np.ndarray:
        if self.task_velocity == "zero":
            return np.zeros(2)
        return np.array(
            [
                rs.uniform(low=STATE_RANGES[2][0], high=STATE_RANGES[2][1]),
                rs.uniform(low=STATE_RANGES[3][0], high=STATE_RANGES[3][1]),
            ]
        )

    def _ego_state(self, rs: np.random.RandomState) -> np.ndarray:
        """Egocentric: the environment's radius-aware cell sampler, at rest, with a
        uniform heading (unicycle states carry its cosine and sine)."""
        xy = self.env.geometry.sample(rs)
        heading = rs.uniform(-np.pi, np.pi)
        tail = [np.cos(heading), np.sin(heading)] if self.env.action_mode == "unicycle" else [0, 0]
        return np.r_[xy, 0.0, 0.0, heading, tail]

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """A position uniform over the maze's free space, ``TASK_WALL_MARGIN`` from
        the walls; velocity per ``task_velocity`` (uniform over the state ranges, or
        zero). Egocentric views use :meth:`_ego_state`."""
        if self.env.view == "egocentric":
            return self._ego_state(np.random.RandomState(seed))
        return self._free_state(np.random.RandomState(seed))

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """An independent draw from the same distribution, redrawn until it is at
        least the success radius from the start so the task is not solved at reset.
        Egocentric sampling fails after 10,000 unsuccessful goal draws."""
        rs = np.random.RandomState(seed)
        if self.env.view == "egocentric":
            self._ego_state(rs)  # the start's draw
            for _ in range(10_000):
                goal = self._ego_state(rs)
                if np.linalg.norm(goal[:2] - np.asarray(start_state)[:2]) > self.env.success_radius:
                    return goal
            raise ValueError("could not sample an egocentric goal outside the success radius")
        self._free_state(rs)  # the start's draw
        while True:
            goal = self._free_state(rs)
            if np.linalg.norm(goal[:2] - np.asarray(start_state)[:2]) >= SUCCESS_DIST:
                return goal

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

    # -- measures: geodesic and straight-line goal distance ---------------------------
    # The geodesic is the shortest path around the walls. The free space is a
    # union of unit cells, so the path is a polyline that bends only at wall-cell
    # corners: a visibility graph over those corners, with the corner-to-corner
    # table built once per maze. The particle is treated as a point (its 0.1
    # radius would inflate the corners by at most a few hundredths). It is a
    # measure, not the success test: ``evaluate`` judges the straight line, and
    # near a wall corner the geodesic can exceed SUCCESS_DIST for a success.

    def _cell_boxes(self, kind: int) -> np.ndarray:
        """(n, 4) ``xmin, ymin, xmax, ymax`` of every cell of ``kind`` in particle coordinates."""
        cells = np.argwhere(self.env.maze_arr == kind).astype(np.float64) - QPOS_CELL_OFFSET
        return np.concatenate([cells - 0.5, cells + 0.5], axis=1)

    @cached_property
    def _wall_boxes(self) -> np.ndarray:
        return self._cell_boxes(WALL)

    @cached_property
    def _free_boxes(self) -> np.ndarray:
        kinds = [int(k) for k in np.unique(self.env.maze_arr) if k != WALL]
        return np.concatenate([self._cell_boxes(k) for k in kinds])

    def _visible(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether the segment a-b stays inside the closed union of free cells.

        Closed cells let a path run along a wall face or through a corner; a seam
        between two wall cells lies in no free cell and so blocks the segment. A
        pinch point (:attr:`_pinch_points`) lies in two free cells yet has no
        width to pass through, so a segment touching one is blocked too.
        """
        if self._touches_pinch(a, b):
            return False
        d = b - a
        covered: list[tuple[float, float]] = []
        for xmin, ymin, xmax, ymax in self._free_boxes:
            t0, t1 = 0.0, 1.0
            for lo, hi, p0, dp in ((xmin, xmax, a[0], d[0]), (ymin, ymax, a[1], d[1])):
                if abs(dp) < 1e-12:
                    if not lo - 1e-9 <= p0 <= hi + 1e-9:
                        t0, t1 = 1.0, 0.0
                        break
                    continue
                ta, tb = sorted(((lo - p0) / dp, (hi - p0) / dp))
                t0, t1 = max(t0, ta), min(t1, tb)
            if t1 >= t0 - 1e-9:
                covered.append((t0, t1))
        reach = 0.0
        for t0, t1 in sorted(covered):
            if t0 > reach + 1e-9:
                return False
            reach = max(reach, t1)
        return reach >= 1.0 - 1e-9

    @cached_property
    def _pinch_points(self) -> np.ndarray:
        """(n, 2) points where two wall cells touch only at a corner, the other
        two cells around it free: the free cells meet there at zero width."""
        wall = self.env.maze_arr == WALL
        diag = wall[:-1, :-1] & wall[1:, 1:] & ~wall[1:, :-1] & ~wall[:-1, 1:]
        anti = wall[1:, :-1] & wall[:-1, 1:] & ~wall[:-1, :-1] & ~wall[1:, 1:]
        return np.argwhere(diag | anti).astype(np.float64) + 0.5 - QPOS_CELL_OFFSET

    def _touches_pinch(self, a: np.ndarray, b: np.ndarray) -> bool:
        d = b - a
        for p in self._pinch_points:
            t = float(np.clip(np.dot(p - a, d) / max(float(np.dot(d, d)), 1e-24), 0.0, 1.0))
            if np.linalg.norm(a + t * d - p) < 1e-9:
                return True
        return False

    @cached_property
    def _corner_graph(self) -> tuple[np.ndarray, np.ndarray]:
        """Wall-cell corners and their all-pairs shortest-path table along visible edges."""
        corners = np.unique(
            np.concatenate(
                [self._wall_boxes[:, [i, j]] for i, j in ((0, 1), (0, 3), (2, 1), (2, 3))]
            ),
            axis=0,
        )
        n = len(corners)
        dist = np.full((n, n), np.inf)
        for i in range(n):
            dist[i, i] = 0.0
            for j in range(i + 1, n):
                if self._visible(corners[i], corners[j]):
                    dist[i, j] = dist[j, i] = float(np.linalg.norm(corners[i] - corners[j]))
        for k in range(n):  # Floyd-Warshall; n is a few dozen for the shipped mazes
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        return corners, dist

    def _in_free_space(self, xy: np.ndarray) -> bool:
        b = self._free_boxes
        inside = (xy[0] >= b[:, 0]) & (xy[0] <= b[:, 2]) & (xy[1] >= b[:, 1]) & (xy[1] <= b[:, 3])
        return bool(np.any(inside))

    def measure(self, state: np.ndarray, task: Any) -> dict[str, np.ndarray]:
        """``goal_distance``: the geodesic from ``state`` to the goal state
        ``task`` in maze units, the shortest route around the walls (straight
        when the goal is in view); ``straight_distance``: the straight line,
        which understates it whenever a wall lies between the two. Both take
        ``(*, S)`` states (position in the first two coordinates) and return
        ``(*)``; a position inside a wall is an error."""
        if task is None:
            raise TypeError(f"{type(self).__name__}.measure() judges a goal state; got None")
        if self.env.view == "egocentric":
            raise NotImplementedError("measure() covers the top-down maze coordinates only")
        lead = np.asarray(state).shape[:-1]
        states = np.asarray(state, dtype=np.float64)[..., :2].reshape(-1, 2)
        goals = np.broadcast_to(np.asarray(task, dtype=np.float64)[..., :2], (len(states), 2))
        corners, table = self._corner_graph
        geodesic = np.empty(len(states))
        for k, (a, b) in enumerate(zip(states, goals, strict=True)):
            if not (self._in_free_space(a) and self._in_free_space(b)):
                raise ValueError(f"measure: position inside a wall (state {a}, goal {b})")
            if self._visible(a, b):
                geodesic[k] = float(np.linalg.norm(a - b))
                continue
            from_a = np.array(
                [np.linalg.norm(a - c) if self._visible(a, c) else np.inf for c in corners]
            )
            to_b = np.array(
                [np.linalg.norm(c - b) if self._visible(c, b) else np.inf for c in corners]
            )
            geodesic[k] = float(np.min(from_a[:, None] + table + to_b[None, :]))
        straight = np.linalg.norm(states - goals, axis=-1)
        return {
            "goal_distance": geodesic.reshape(lead),
            "straight_distance": straight.reshape(lead),
        }

    def close(self) -> None:
        self.env.close()

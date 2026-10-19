"""PointMazeAgentEnv: the AgentEnv surface over the mujoco point maze.

``maze`` is a preset name or a raw maze-spec string (the layout knob);
``density_scale`` and ``damping_scale`` scale geom density and joint damping at
MJCF build time (the dynamics knobs). No gymnasium surface ->
``SyncVectorAgentEnv`` only.
"""

from functools import cached_property
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pointmaze.env import (
    MAZE_SPECS,
    STATE_RANGES,
    U_MAZE,
    U_MAZE_EVAL,
    WALL,
    PointMazeEnv,
)

SUCCESS_DIST = 0.5
# The MJCF puts the particle body at (1.2, 1.2) and wall cubes at index + 1, so
# the particle's qpos for maze cell (i, j) is centred at (i - 0.2, j - 0.2).
QPOS_CELL_OFFSET = 0.2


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
        # The cell's centre in particle coordinates is the index minus
        # QPOS_CELL_OFFSET; jittering around the bare index put every draw in
        # the +x/+y quarter of its cell.
        qpos = cell - QPOS_CELL_OFFSET + rs.uniform(low=-0.25, high=0.25, size=2)
        return np.concatenate([qpos, self._random_velocity(rs)], axis=0)

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """U-maze: a uniform position in the corridor; other mazes: a random empty
        cell, jittered +-0.25 around its centre. Velocities uniform over the state
        ranges."""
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
        goal_cell = self._cell(
            rs, exclude=tuple(map(float, np.round(start_state[:2] + QPOS_CELL_OFFSET)))
        )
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
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < SUCCESS_DIST)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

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

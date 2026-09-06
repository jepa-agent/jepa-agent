"""OGBench point-maze state vectors: layout, success criterion, and sim state I/O.

Every point-maze task shares one 9-dim state — the mmbench2 OGBench observation
``[xy, vel, goal, xy - goal, ||xy - goal||] / 20`` — and the same success rule
(agent within ``goal_tol`` of the goal), so a single :class:`OGBenchPointMazeTask`
covers all of them; instances differ only in which maze they load. Verified
against the mmbench2 data by ``tests/envs/test_ogbench_collections.py``.

The state vector feeds only ``restore`` (init the sim) and ``eval`` (success);
the world model itself conditions on the rendered frame + actions, so the velocity
block never reaches the model. ``build_state``/``restore`` touch the MuJoCo sim and
import numpy only; importing this module never boots the sim.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult

#: mmbench2 divides the raw point-maze observation by this before storing it.
OBS_SCALE = 20.0
#: OGBench point mazes count success when the agent is within this of the goal.
POINT_GOAL_TOL = 1.0


def _layout(**spans: int) -> Mapping[str, slice]:
    layout, start = {}, 0
    for name, width in spans.items():
        layout[name] = slice(start, start + width)
        start += width
    return MappingProxyType(layout)


#: [xy, vel, goal, xy - goal, dist] — all divided by OBS_SCALE.
POINT_MAZE_LAYOUT = _layout(xy=2, vel=2, goal=2, xy_to_goal=2, dist=1)  # 9 dims


class OGBenchPointMazeTask:
    """One OGBench point-maze (``pointmaze-<maze>-v0``) as this repo consumes it.

    ``needs_register`` is True for the maze variants this repo registers itself
    (arena via OGBench's factory, bottleneck/circle/spiral via the vendored one);
    ``medium`` is registered by importing ``ogbench.locomaze``.
    """

    action_dim = 2
    layout = POINT_MAZE_LAYOUT
    control_mode = None  # OGBench mazes take a raw 2-d action; kept for API parity

    def __init__(self, env_id: str, maze_type: str, needs_register: bool = True) -> None:
        self.env_id = env_id
        self.maze_type = maze_type
        self.needs_register = needs_register

    @property
    def state_dim(self) -> int:
        return max(s.stop for s in self.layout.values())

    def _xy(self, state: np.ndarray, key: str) -> np.ndarray:
        s = self.layout[key]
        return state[s]

    def build_state(self, base: Any, prev_xy: np.ndarray | None = None) -> np.ndarray:
        """Read the live maze into the 9-dim observation.

        ``prev_xy`` is the agent xy one env step before the current frame (the
        wrapper tracks it); ``None`` means "at rest" (velocity zero), used for the
        initial frame.
        """
        xy = np.asarray(base.get_xy(), dtype=np.float64)
        goal = np.asarray(base.get_oracle_rep(), dtype=np.float64)
        vel = np.zeros_like(xy) if prev_xy is None else xy - np.asarray(prev_xy, dtype=np.float64)
        rel = xy - goal
        dist = np.array([np.linalg.norm(rel)])
        state = np.concatenate([xy, vel, goal, rel, dist]) / OBS_SCALE
        assert state.shape == (self.state_dim,), (self.env_id, state.shape)
        return state

    def restore(self, base: Any, state: np.ndarray) -> None:
        """Place the agent and goal from a state vector; velocity zeroed."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"{self.env_id} expects a {self.state_dim}-dim state, got {state.shape}"
            )
        raw = state * OBS_SCALE
        base.set_goal(goal_xy=self._xy(raw, "goal"))
        base.set_state(self._xy(raw, "xy"), np.zeros(base.model.nv))

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """OGBench maze success: agent within ``goal_tol`` (raw units) of the goal."""
        dist_raw = float(cur_state[self.layout["dist"]][0]) * OBS_SCALE
        success = dist_raw <= POINT_GOAL_TOL
        state_dist = float(np.linalg.norm(self._xy(cur_state, "xy") - self._xy(goal_state, "xy")))
        return EvalResult(success=success, metrics={"state_dist": state_dist * OBS_SCALE})

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """Success state: the agent sitting on the goal, at rest."""
        goal = init_state.copy()
        goal[self.layout["xy"]] = init_state[self.layout["goal"]]
        goal[self.layout["vel"]] = 0.0
        goal[self.layout["xy_to_goal"]] = 0.0
        goal[self.layout["dist"]] = 0.0
        return goal


#: Keyed by registry env name. ``medium`` comes from OGBench's own
#: ``pointmaze-medium-v0``; the rest this repo registers (see wrapper/tasks).
TASKS: dict[str, OGBenchPointMazeTask] = {
    "ogbench_point_arena": OGBenchPointMazeTask("pointmaze-arena-v0", "arena"),
    "ogbench_point_maze": OGBenchPointMazeTask(
        "pointmaze-medium-v0", "medium", needs_register=False
    ),
    "ogbench_point_bottleneck": OGBenchPointMazeTask("pointmaze-bottleneck-v0", "bottleneck"),
    "ogbench_point_circle": OGBenchPointMazeTask("pointmaze-circle-v0", "circle"),
    "ogbench_point_spiral": OGBenchPointMazeTask("pointmaze-spiral-v0", "spiral"),
}

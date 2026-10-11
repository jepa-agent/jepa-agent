"""OGBench task state I/O: env construction, state layout, restore, success.

One :class:`OGBenchTask` per env family — ``locomaze`` point-maze and
``manipspace`` cube — so :class:`~jepa_agent.envs.ogbench.wrapper.OGBenchAgentEnv`
delegates to the task and never branches on which env it is. ``build_state`` /
``restore`` / ``eval`` touch the live sim but import only numpy; constructing the
sim is ``make_env``'s job (its imports are local), so importing this module never
boots MuJoCo. Verified against the mmbench2 / expert collections by the
``tests/envs/test_ogbench*`` tests.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult


def _layout(**spans: int) -> Mapping[str, slice]:
    layout, start = {}, 0
    for name, width in spans.items():
        layout[name] = slice(start, start + width)
        start += width
    return MappingProxyType(layout)


# -- task base --------------------------------------------------------------


class OGBenchTask(ABC):
    """One OGBench env family: how to build its sim, its state layout, and the
    four state operations. Subclasses set the spec as class attributes, implement
    ``make_env`` plus the state ops, and (for envs with proprioception or
    per-substep bookkeeping) override ``read_proprio`` / ``pre_substep``."""

    env_id: str
    action_dim: int
    #: control steps the sim advances per stored frame (one wrapper step).
    action_repeat: int
    #: proprioception width; the default zero-placeholder envs keep this at 1.
    proprio_dim: int = 1
    layout: Mapping[str, slice]

    @property
    def state_dim(self) -> int:
        return max(s.stop for s in self.layout.values())

    @abstractmethod
    def make_env(self, image_size: int, max_episode_steps: int) -> Any:
        """Build and return the underlying gymnasium env (MuJoCo imported here)."""

    @abstractmethod
    def build_state(self, base: Any, ctx: Any = None) -> np.ndarray:
        """Read the live sim into the state vector. ``ctx`` is this task's
        :meth:`pre_substep` value from the last sub-step (``None`` at rest)."""

    @abstractmethod
    def restore(self, base: Any, state: np.ndarray) -> None:
        """Write a state vector back into the sim."""

    @abstractmethod
    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Success verdict + metrics, transcribed from the env's native criterion."""

    @abstractmethod
    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """A success state derived from an initial one (random-goal sampling)."""

    def measure(self, goal_state: np.ndarray, cur_state: np.ndarray) -> dict[str, np.ndarray]:
        """Named measures of ``(*, S)`` states against a goal state, each ``(*)``
        (:meth:`AgentEnv.measure`): ``goal_distance`` is what :meth:`eval`
        thresholds. Opt-in; the default raises."""
        raise NotImplementedError(f"{type(self).__name__} has no measures")

    def pre_substep(self, base: Any) -> Any:
        """Context captured before each env sub-step; default: none tracked."""
        return None

    def read_proprio(self, base: Any) -> np.ndarray:
        """Proprioception for the current frame; default: a zero placeholder."""
        return np.zeros(self.proprio_dim, dtype=np.float32)

    def render(self, base: Any) -> np.ndarray:
        """The current frame as (H, W, 3) uint8 from the env's default camera."""
        return np.asarray(base.render(), dtype=np.uint8)


# -- point maze (locomaze) --------------------------------------------------

#: mmbench2 divides the raw point-maze observation by this before storing it.
OBS_SCALE = 20.0
#: OGBench point mazes count success when the agent is within this of the goal.
POINT_GOAL_TOL = 1.0
#: [xy, vel, goal, xy - goal, dist] — all divided by OBS_SCALE.
POINT_MAZE_LAYOUT = _layout(xy=2, vel=2, goal=2, xy_to_goal=2, dist=1)  # 9 dims


class PointMazeTask(OGBenchTask):
    """One OGBench point-maze (``pointmaze-<maze>-v0``) as this repo consumes it.

    All point mazes share the 9-dim ``[xy, vel, goal, xy - goal, ||xy - goal||]
    / OBS_SCALE`` observation and the same success rule, so instances differ only
    in which maze they load (``maze_type``; ids OGBench does not register itself
    are registered by :mod:`jepa_agent.envs.ogbench.tasks`).
    The velocity block is the last env step's displacement, so the wrapper tracks
    the agent xy across the repeat (``pre_substep``).
    """

    action_dim = 2
    action_repeat = 4
    proprio_dim = 1  # OGBench mazes have no proprioception
    layout = POINT_MAZE_LAYOUT

    def __init__(self, env_id: str, maze_type: str) -> None:
        self.env_id = env_id
        self.maze_type = maze_type

    def make_env(self, image_size: int, max_episode_steps: int) -> Any:
        import gymnasium

        import jepa_agent.envs.ogbench.tasks  # noqa: F401  (registers the maze ids)

        # ob_type="states": cheap qpos obs, and set_goal only moves the visible
        # target marker in this mode (used by restore).
        return gymnasium.make(
            self.env_id,
            render_mode="rgb_array",
            ob_type="states",
            width=image_size,
            height=image_size,
            max_episode_steps=max_episode_steps,
        )

    def _xy(self, state: np.ndarray, key: str) -> np.ndarray:
        return state[self.layout[key]]

    def pre_substep(self, base: Any) -> np.ndarray:
        return np.asarray(base.get_xy(), dtype=np.float64)  # xy before this env step

    def build_state(self, base: Any, ctx: Any = None) -> np.ndarray:
        xy = np.asarray(base.get_xy(), dtype=np.float64)
        goal = np.asarray(base.get_oracle_rep(), dtype=np.float64)
        vel = np.zeros_like(xy) if ctx is None else xy - np.asarray(ctx, dtype=np.float64)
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
        """Success: the agent within ``POINT_GOAL_TOL`` (raw units) of the goal
        state's agent position — OGBench's tolerance applied to the bound goal
        rather than to the maze's own marker (the state's ``dist`` entry), so the
        verdict follows whatever goal the planner was shown."""
        state_dist = float(np.linalg.norm(self._xy(cur_state, "xy") - self._xy(goal_state, "xy")))
        state_dist *= OBS_SCALE
        return EvalResult(success=state_dist <= POINT_GOAL_TOL, metrics={"state_dist": state_dist})

    def measure(self, goal_state: np.ndarray, cur_state: np.ndarray) -> dict[str, np.ndarray]:
        """``goal_distance``: the agent's straight-line distance to the goal
        state's agent position in raw maze units, the quantity :meth:`eval`
        holds under ``POINT_GOAL_TOL`` (a straight line: the locomaze layouts
        carry no wall geometry here)."""
        cur = np.asarray(cur_state, dtype=np.float64)[..., self.layout["xy"]]
        goal = np.asarray(goal_state, dtype=np.float64)[..., self.layout["xy"]]
        return {"goal_distance": OBS_SCALE * np.linalg.norm(cur - goal, axis=-1)}

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """Success state: the agent sitting on the goal, at rest."""
        goal = init_state.copy()
        goal[self.layout["xy"]] = init_state[self.layout["goal"]]
        goal[self.layout["vel"]] = 0.0
        goal[self.layout["xy_to_goal"]] = 0.0
        goal[self.layout["dist"]] = 0.0
        return goal


# -- cube (manipspace) ------------------------------------------------------

#: object free-joint position inside the 21-dim cube qpos (arm 6 + gripper 8 +
#: object 7). Verified against the dataset's privileged_block_0_pos.
CUBE_BLOCK_SLICE = slice(14, 17)
#: the arm's 6 joints and the gripper's 8 ahead of the object in the cube qpos.
CUBE_ARM_SLICE = slice(0, 14)
#: OGBench cube success tolerance (metres) on the block-to-target distance.
CUBE_SUCCESS_DIST = 0.04
#: state = qpos(21) + qvel(20); restore feeds it straight back via set_state.
CUBE_LAYOUT = _layout(qpos=21, qvel=20)  # 41 dims
#: the 19 proprioception fields of OGBench's ``compute_ob_info``, sorted by key —
#: the order the LeWM collection stores them in (``proprio_<key>`` groups).
CUBE_PROPRIO_KEYS = (
    "proprio/effector_pos",  # 3
    "proprio/effector_yaw",  # 1
    "proprio/gripper_contact",  # 1
    "proprio/gripper_opening",  # 1
    "proprio/gripper_vel",  # 1
    "proprio/joint_pos",  # 6
    "proprio/joint_vel",  # 6
)


#: OGBench's pixel-task look, which the LeWM ``cube_single_expert`` collection was
#: rendered with: the ``front_pixels`` camera and the gripper materials recoloured to
#: OGBench's purple. Applied to the compiled model (OGBench compiles once, in
#: ``__init__``), so it survives resets; frames then match the collection to a mean
#: absolute pixel difference below 1 (renderer edge differences only).
CUBE_CAMERA = "front_pixels"
_CUBE_GRIPPER_MATERIALS = ("ur5e/robotiq/black", "ur5e/robotiq/pad_gray")


class CubeTask(OGBenchTask):
    """OGBench ``cube-single-v0`` (manipspace) as an evaluation env.

    State is the raw sim ``qpos``(21) + ``qvel``(20); restore is
    ``set_state(qpos, qvel)`` (OGBench's own). Success is the block-to-goal
    distance under OGBench's native 0.04 m tolerance, measured against the goal
    state's block pose (goals come from dataset episodes: ``task_source:
    dset_final``; a derived init->goal is undefined for manipulation). Each stored
    frame is exactly one env step (action_repeat 1); the arm reports 19-dim
    proprioception. Frames use :data:`CUBE_CAMERA` and the recoloured gripper so
    they match the LeWM collection the models train on.
    """

    env_id = "cube-single-v0"
    action_dim = 5
    action_repeat = 1
    proprio_dim = 19
    layout = CUBE_LAYOUT

    def make_env(self, image_size: int, max_episode_steps: int) -> Any:
        import gymnasium
        import ogbench  # noqa: F401  (registers manipspace cube-single-v0)

        # visualize_info=False: no success recolouring / target markers, so the
        # rendered frames match the collected dataset pixels.
        env = gymnasium.make(
            self.env_id,
            render_mode="rgb_array",
            width=image_size,
            height=image_size,
            visualize_info=False,
            max_episode_steps=max_episode_steps,
        )
        base: Any = env.unwrapped
        for material in _CUBE_GRIPPER_MATERIALS:
            base.model.mat_rgba[base.model.mat(material).id] = base._colors["purple"]
        return env

    def render(self, base: Any) -> np.ndarray:
        return np.asarray(base.render(camera=CUBE_CAMERA), dtype=np.uint8)

    def build_state(self, base: Any, ctx: Any = None) -> np.ndarray:
        qpos = np.asarray(base.data.qpos, dtype=np.float64).ravel()
        qvel = np.asarray(base.data.qvel, dtype=np.float64).ravel()
        state = np.concatenate([qpos, qvel])
        assert state.shape == (self.state_dim,), (self.env_id, state.shape)
        return state

    def restore(self, base: Any, state: np.ndarray) -> None:
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"{self.env_id} expects a {self.state_dim}-dim state, got {state.shape}"
            )
        lay = self.layout
        base.set_state(state[lay["qpos"]], state[lay["qvel"]])

    def read_proprio(self, base: Any) -> np.ndarray:
        info = base.compute_ob_info()
        parts = [np.asarray(info[k], dtype=np.float32).ravel() for k in CUBE_PROPRIO_KEYS]
        proprio = np.concatenate(parts)
        assert proprio.shape == (self.proprio_dim,), proprio.shape
        return proprio

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Native cube success: the block within CUBE_SUCCESS_DIST of the goal
        block pose. Both states carry the block at ``qpos[14:17]``."""
        cur_block = np.asarray(cur_state)[CUBE_BLOCK_SLICE]
        goal_block = np.asarray(goal_state)[CUBE_BLOCK_SLICE]
        block_dist = float(np.linalg.norm(cur_block - goal_block))
        return EvalResult(
            success=block_dist <= CUBE_SUCCESS_DIST, metrics={"block_dist": block_dist}
        )

    def measure(self, goal_state: np.ndarray, cur_state: np.ndarray) -> dict[str, np.ndarray]:
        """``goal_distance``: the block's distance to the goal block position in
        metres, the quantity :meth:`eval` holds under ``CUBE_SUCCESS_DIST``;
        ``arm_distance``: the arm and gripper joints' distance to the goal's, in
        joint units (``qpos[:14]``), so a segment in which only the arm moves
        shows as arm motion without block motion."""
        cur = np.asarray(cur_state, dtype=np.float64)
        goal = np.asarray(goal_state, dtype=np.float64)
        return {
            "goal_distance": np.linalg.norm(
                cur[..., CUBE_BLOCK_SLICE] - goal[..., CUBE_BLOCK_SLICE], axis=-1
            ),
            "arm_distance": np.linalg.norm(
                cur[..., CUBE_ARM_SLICE] - goal[..., CUBE_ARM_SLICE], axis=-1
            ),
        }

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "cube goals come from dataset segments (task_source=dset); deriving a "
            "random goal from a single init state is not defined for manipulation"
        )


# -- registry ---------------------------------------------------------------

#: Keyed by registry env name. ``ogbench_point_maze`` is OGBench's own
#: ``pointmaze-medium-v0``; the other ids are registered by tasks.py.
TASKS: dict[str, OGBenchTask] = {
    "ogbench_point_arena": PointMazeTask("pointmaze-arena-v0", "arena"),
    "ogbench_point_maze": PointMazeTask("pointmaze-medium-v0", "medium"),
    "ogbench_point_bottleneck": PointMazeTask("pointmaze-bottleneck-v0", "bottleneck"),
    "ogbench_point_circle": PointMazeTask("pointmaze-circle-v0", "circle"),
    "ogbench_point_spiral": PointMazeTask("pointmaze-spiral-v0", "spiral"),
    "ogbench_cube_single": CubeTask(),
}

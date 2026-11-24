"""ManiSkill3 tabletop tasks: one self-contained class per task.

The state vector is the task's ManiSkill ``state`` observation: ``qpos`` (9) +
``qvel`` (9) + the task's ``_get_obs_extra`` entries in insertion order. The
layouts mirror ManiSkill 3.0.1 sources and are verified against the mmbench2 data
by ``tests/envs/test_maniskill_collections.py``; poses are ``[xyz, quat wxyz]`` as
in SAPIEN's ``raw_pose``.

Each task is one :class:`ManiSkillTask` subclass carrying everything specific to
it — its ``layout``, success thresholds, and the four operations a task defines:
``eval`` (success + metrics), ``goal_from_init`` (a success state), ``build_state``
(read the live sim into a state vector), and ``restore`` (write one back).
:data:`TASKS` maps the registry name to an instance. Related tasks share a base
(push/pull, the two picks), so a new task is a new class plus one :data:`TASKS`
entry — no branch chains to edit.

``eval``/``goal_from_init`` are pure numpy, so success checks run in dataloader
workers with no simulator; ``build_state``/``restore`` touch SAPIEN and import
torch lazily, so importing this module never boots the sim. Thresholds are science
constants transcribed from each task's ``evaluate()`` (see docs/envs/maniskill.md):
task-specific ones live on the task class, and the handful shared across unrelated
tasks stay module-level below.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult

# -- constants shared across unrelated tasks --------------------------------
#: ManiSkill pads Panda qvel with 2 gripper-finger dims; is_static ignores them.
_ARM_JOINTS = 7
#: Panda is_static threshold on arm-joint velocities (pick / banana / poke / stack).
STATIC_QVEL_THRESH = 0.2
#: PickCube/PickSingleYCB/Reach goal_thresh: object (or TCP) within this of the goal.
GOAL_THRESH = 0.025
#: Cube half size (Push/Pull/Stack cubes are 0.02): stack geometry + resting z.
CUBE_HALF_SIZE = 0.02
#: Panda root xy in every tabletop scene (``TableSceneBuilder`` places the robot
#: at (-0.615, 0, 0)); PullCubeTool measures success from it and the base is not
#: part of the state vector.
PANDA_BASE_XY = np.array([-0.615, 0.0])


# -- state-vector helpers (pure numpy) --------------------------------------


def _layout(**spans: int) -> Mapping[str, slice]:
    """Build contiguous named slices from ordered span widths."""
    layout, start = {}, 0
    for name, width in spans.items():
        layout[name] = slice(start, start + width)
        start += width
    return MappingProxyType(layout)


def _state_dim(layout: Mapping[str, slice]) -> int:
    return max(s.stop for s in layout.values())


def _is_arm_static(state: np.ndarray, layout: Mapping[str, slice]) -> bool:
    qvel = state[layout["qvel"]]
    return bool(np.max(np.abs(qvel[:_ARM_JOINTS])) <= STATIC_QVEL_THRESH)


def _pos(state: np.ndarray, layout: Mapping[str, slice], key: str) -> np.ndarray:
    """Leading xyz of a pose or position block."""
    s = layout[key]
    return state[s.start : s.start + 3]


def _set_pos(vec: np.ndarray, layout: Mapping[str, slice], key: str, xyz: np.ndarray) -> None:
    s = layout[key]
    vec[s.start : s.start + 3] = xyz


# -- sim helpers (torch/SAPIEN imported lazily, only when called) ------------


def as_numpy(x: Any) -> np.ndarray:
    """Torch-or-numpy -> numpy, squeezing the sim's leading batch dim of 1."""
    arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _pose7(actor: Any) -> np.ndarray:
    return as_numpy(actor.pose.raw_pose).astype(np.float64)


def _set_actor(actor: Any, pose7: np.ndarray, kinematic: bool = False) -> None:
    import torch
    from mani_skill.utils.structs.pose import Pose

    pose = Pose.create_from_pq(
        p=torch.as_tensor(pose7[:3], dtype=torch.float32)[None],
        q=torch.as_tensor(pose7[3:7], dtype=torch.float32)[None],
    )
    actor.set_pose(pose)
    if not kinematic:
        zeros = torch.zeros(1, 3)
        actor.set_linear_velocity(zeros)
        actor.set_angular_velocity(zeros)


# -- task base --------------------------------------------------------------


class ManiSkillTask(ABC):
    """One ManiSkill task: its static spec plus the four task operations.

    Control modes and action dims match mmbench2's ``MANISKILL_TASKS`` /
    ``tasks.json`` (pick-cube and reach: ``pd_ee_delta_pos`` 4d; all others
    ``pd_ee_delta_pose`` 7d) and are pinned by the data. Subclasses supply the
    spec and ``layout`` as class attributes, ``eval``, and three state-I/O hooks;
    the template methods here add the shared ``qpos``/``qvel`` prefix and checks.
    """

    env_id: str
    control_mode: str
    action_dim: int
    layout: Mapping[str, slice]
    #: YCB model pinned into ``all_model_ids`` (PickSingleYCB-v1), else None.
    model_id: str | None = None
    #: mmbench2 carries no proprioception; the collections store a zeros(1) placeholder.
    proprio_dim: int = 1
    #: Attributes of the unwrapped env that only mark the goal (no collision shapes);
    #: ``ManiSkillAgentEnv(hide_goal=True)`` stops rendering them.
    goal_markers: tuple[str, ...] = ()

    @property
    def state_dim(self) -> int:
        return _state_dim(self.layout)

    @abstractmethod
    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Success verdict + metrics, transcribed from the task's ``evaluate()``."""

    def build_state(self, base: Any) -> np.ndarray:
        """Read the live sim into the task's state vector (``qpos`` + ``qvel`` + extra)."""
        qpos = as_numpy(base.agent.robot.get_qpos())
        qvel = as_numpy(base.agent.robot.get_qvel())
        parts = [qpos, qvel, *self._extra_state(base)]
        state = np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts])
        assert state.shape == (self.state_dim,), (self.env_id, state.shape, self.state_dim)
        return state

    def restore(self, base: Any, state: np.ndarray) -> None:
        """Write a state vector back into the sim: robot qpos/qvel, then actors."""
        import torch

        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"{self.env_id} expects a {self.state_dim}-dim state, got {state.shape}"
            )
        lay = self.layout
        # agent.reset also resets the controller so delta targets track the new pose
        base.agent.reset(torch.as_tensor(state[lay["qpos"]], dtype=torch.float32)[None])
        base.agent.robot.set_qvel(torch.as_tensor(state[lay["qvel"]], dtype=torch.float32)[None])
        self._restore_actors(base, state)

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """Derive a success state from an initial state: the object at the goal,
        everything else (arm pose, goal location) kept; velocities zeroed."""
        goal = init_state.copy()
        goal[self.layout["qvel"]] = 0.0
        self._set_goal(goal, init_state)
        return goal

    # hooks ------------------------------------------------------------------

    @abstractmethod
    def _extra_state(self, base: Any) -> list[np.ndarray]:
        """The task's ``_get_obs_extra`` entries, read from the live sim, in order."""

    @abstractmethod
    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        """Place the task's objects/goal markers from the state vector."""

    @abstractmethod
    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        """Move the movable object(s) to their success configuration, in place."""


# -- pick tasks -------------------------------------------------------------


class _PickToGoalTask(ManiSkillTask):
    """Pick tasks: object carried to the goal site and the arm static.

    ``evaluate()``: ``norm(goal - obj) <= GOAL_THRESH`` and ``is_static``. Goal
    derivation is shared; each subclass differs only in layout/state I/O.
    """

    goal_markers = ("goal_site",)

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        lay = self.layout
        obj_to_goal = float(np.linalg.norm(cur_state[lay["obj_to_goal_pos"]]))
        success = obj_to_goal <= GOAL_THRESH and _is_arm_static(cur_state, lay)
        state_dist = float(
            np.linalg.norm(_pos(cur_state, lay, "obj_pose") - _pos(goal_state, lay, "obj_pose"))
        )
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        lay = self.layout
        _set_pos(goal, lay, "obj_pose", init_state[lay["goal_pos"]])
        goal[lay["obj_to_goal_pos"]] = 0.0
        goal[lay["tcp_to_obj_pos"]] = _pos(goal, lay, "obj_pose") - _pos(goal, lay, "tcp_pose")


class PickCube(_PickToGoalTask):
    env_id = "PickCube-v1"
    control_mode = "pd_ee_delta_pos"
    action_dim = 4
    layout = _layout(
        qpos=9,
        qvel=9,
        is_grasped=1,
        tcp_pose=7,
        goal_pos=3,
        obj_pose=7,
        tcp_to_obj_pos=3,
        obj_to_goal_pos=3,
    )  # 42 dims

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        cube = _pose7(base.cube)
        goal_p = as_numpy(base.goal_site.pose.p)
        grasped = np.array([float(as_numpy(base.agent.is_grasping(base.cube)))])
        return [grasped, tcp_pose, goal_p, cube, cube[:3] - tcp_pose[:3], goal_p - cube[:3]]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.cube, state[lay["obj_pose"]])
        goal = np.concatenate([state[lay["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
        _set_actor(base.goal_site, goal, kinematic=True)


class PickCubePose(PickCube):
    """PickCube-v1 under the 7-D ``pd_ee_delta_pose`` controller of the other cube tasks
    (state, restore and success unchanged), so one action space covers all four and
    ManiSkill's ``pd_ee_delta_pose`` PickCube policy can drive it. mmbench2's PickCube
    data is 4-D ``pd_ee_delta_pos`` (``maniskill_pickcube``)."""

    control_mode = "pd_ee_delta_pose"
    action_dim = 7


class PickBanana(_PickToGoalTask):
    env_id = "PickSingleYCB-v1"
    control_mode = "pd_ee_delta_pose"
    action_dim = 7
    model_id = "011_banana"
    layout = _layout(
        qpos=9,
        qvel=9,
        tcp_pose=7,
        goal_pos=3,
        is_grasped=1,
        tcp_to_goal_pos=3,
        obj_pose=7,
        tcp_to_obj_pos=3,
        obj_to_goal_pos=3,
    )  # 45 dims

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        tcp_p = tcp_pose[:3]
        obj = _pose7(base.obj)
        goal_p = as_numpy(base.goal_site.pose.p)
        grasped = np.array([float(as_numpy(base.agent.is_grasping(base.obj)))])
        return [tcp_pose, goal_p, grasped, goal_p - tcp_p, obj, obj[:3] - tcp_p, goal_p - obj[:3]]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.obj, state[lay["obj_pose"]])
        goal = np.concatenate([state[lay["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
        _set_actor(base.goal_site, goal, kinematic=True)


# -- push / pull cube (goal region on the table) ----------------------------


class _GoalRegionCubeTask(ManiSkillTask):
    """PushCube / PullCube: cube xy inside the goal region; identical layout,
    state I/O, and goal derivation. Push additionally requires the cube on the
    table (:attr:`MAX_CUBE_Z`); pull has no height check."""

    control_mode = "pd_ee_delta_pose"
    action_dim = 7
    goal_markers = ("goal_region",)
    layout = _layout(qpos=9, qvel=9, tcp_pose=7, goal_pos=3, obj_pose=7)  # 35 dims
    #: cube xy within this radius of the goal region center (upstream goal_radius).
    GOAL_RADIUS = 0.1
    #: on-table cap on cube z (half_size + 5e-3); ``None`` disables the check.
    MAX_CUBE_Z: float | None = None

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        lay = self.layout
        obj = _pos(cur_state, lay, "obj_pose")
        xy_dist = float(np.linalg.norm(obj[:2] - cur_state[lay["goal_pos"]][:2]))
        success = xy_dist < self.GOAL_RADIUS and (
            self.MAX_CUBE_Z is None or obj[2] < self.MAX_CUBE_Z
        )
        state_dist = float(np.linalg.norm(obj - _pos(goal_state, lay, "obj_pose")))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        goal_p = as_numpy(base.goal_region.pose.p)
        return [tcp_pose, goal_p, _pose7(base.obj)]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.obj, state[lay["obj_pose"]])
        region = np.concatenate([state[lay["goal_pos"]], _pose7(base.goal_region)[3:7]])
        _set_actor(base.goal_region, region, kinematic=True)

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        # cube at the goal region, resting on the table
        target = init_state[self.layout["goal_pos"]].copy()
        target[2] = CUBE_HALF_SIZE
        _set_pos(goal, self.layout, "obj_pose", target)


class PushCube(_GoalRegionCubeTask):
    env_id = "PushCube-v1"
    MAX_CUBE_Z = CUBE_HALF_SIZE + 5e-3  # 0.025: cube must stay on the table


class PullCube(_GoalRegionCubeTask):
    env_id = "PullCube-v1"  # no height check (upstream PullCube has none)


# -- remaining tasks --------------------------------------------------------


class PokeCube(ManiSkillTask):
    env_id = "PokeCube-v1"
    goal_markers = ("goal_region",)
    control_mode = "pd_ee_delta_pose"
    action_dim = 7
    layout = _layout(
        qpos=9,
        qvel=9,
        tcp_pose=7,
        cube_pose=7,
        peg_pose=7,
        goal_pos=3,
        tcp_to_peg_pos=3,
        peg_to_cube_pos=3,
        cube_to_goal_pos=3,
        peghead_to_cube_pos=3,
    )  # 54 dims
    #: cube xy within this radius of the goal region center.
    GOAL_RADIUS = 0.05

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """cube xy inside the goal region and the arm static. The goal center is
        not in the obs, but ``cube_to_goal_pos`` is — read that vector directly."""
        lay = self.layout
        xy_dist = float(np.linalg.norm(cur_state[lay["cube_to_goal_pos"]][:2]))
        success = xy_dist < self.GOAL_RADIUS and _is_arm_static(cur_state, lay)
        state_dist = float(
            np.linalg.norm(_pos(cur_state, lay, "cube_pose") - _pos(goal_state, lay, "cube_pose"))
        )
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        tcp_p = tcp_pose[:3]
        cube = _pose7(base.cube)
        peg = _pose7(base.peg)
        goal_region_p = as_numpy(base.goal_region.pose.p)
        peg_head_p = as_numpy(base.peg_head_pos)
        return [
            tcp_pose,
            cube,
            peg,
            peg[:3],
            peg[:3] - tcp_p,
            cube[:3] - peg[:3],
            goal_region_p - cube[:3],
            peg_head_p - cube[:3],
        ]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.cube, state[lay["cube_pose"]])
        _set_actor(base.peg, state[lay["peg_pose"]])
        cube_p = state[lay["cube_pose"].start : lay["cube_pose"].start + 3]
        region_p = cube_p + state[lay["cube_to_goal_pos"]]
        region_p[2] = 1e-3
        region = np.concatenate([region_p, _pose7(base.goal_region)[3:7]])
        _set_actor(base.goal_region, region, kinematic=True)

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        lay = self.layout
        # goal region center = cube position + cube_to_goal_pos (z stays on the table)
        target = _pos(init_state, lay, "cube_pose") + init_state[lay["cube_to_goal_pos"]]
        target[2] = _pos(init_state, lay, "cube_pose")[2]
        _set_pos(goal, lay, "cube_pose", target)
        goal[lay["cube_to_goal_pos"]] = 0.0
        goal[lay["peg_to_cube_pos"]] = _pos(goal, lay, "cube_pose") - _pos(goal, lay, "peg_pose")
        goal[lay["peghead_to_cube_pos"]] = goal[lay["peg_to_cube_pos"]]


class PullCubeTool(ManiSkillTask):
    env_id = "PullCubeTool-v1"
    control_mode = "pd_ee_delta_pose"
    action_dim = 7
    layout = _layout(qpos=9, qvel=9, tcp_pose=7, cube_pose=7, tool_pose=7)  # 39 dims
    #: cube xy within this distance of the robot base (upstream hardcodes 0.6).
    BASE_RADIUS = 0.6

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """cube pulled to within :attr:`BASE_RADIUS` (xy) of the robot base. The
        base is not observed; it is the scene constant :data:`PANDA_BASE_XY`."""
        lay = self.layout
        cube = _pos(cur_state, lay, "cube_pose")
        base_dist = float(np.linalg.norm(cube[:2] - PANDA_BASE_XY))
        state_dist = float(np.linalg.norm(cube - _pos(goal_state, lay, "cube_pose")))
        return EvalResult(success=base_dist < self.BASE_RADIUS, metrics={"state_dist": state_dist})

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        return [tcp_pose, _pose7(base.cube), _pose7(base.l_shape_tool)]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.cube, state[lay["cube_pose"]])
        _set_actor(base.l_shape_tool, state[lay["tool_pose"]])

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        lay = self.layout
        # cube pulled to 0.3 m in front of the base, same lateral offset and height
        target = _pos(init_state, lay, "cube_pose").copy()
        target[0] = PANDA_BASE_XY[0] + 0.3
        _set_pos(goal, lay, "cube_pose", target)


class Reach(ManiSkillTask):
    env_id = "Reach-v1"  # mmbench2's task, vendored in envs/maniskill/tasks.py
    goal_markers = ("goal_site",)
    control_mode = "pd_ee_delta_pos"
    action_dim = 4
    layout = _layout(qpos=9, qvel=9, tcp_pose=7, goal_pos=3, tcp_to_goal_pos=3)  # 31 dims

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """mmbench2 Reach-v1 ``evaluate()``: TCP within ``GOAL_THRESH`` of the goal."""
        lay = self.layout
        tcp_to_goal = float(np.linalg.norm(cur_state[lay["tcp_to_goal_pos"]]))
        state_dist = float(
            np.linalg.norm(_pos(cur_state, lay, "tcp_pose") - _pos(goal_state, lay, "tcp_pose"))
        )
        return EvalResult(success=tcp_to_goal <= GOAL_THRESH, metrics={"state_dist": state_dist})

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        goal_p = as_numpy(base.goal_site.pose.p)
        return [tcp_pose, goal_p, goal_p - tcp_pose[:3]]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        goal = np.concatenate([state[self.layout["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
        _set_actor(base.goal_site, goal, kinematic=True)

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        lay = self.layout
        # The TCP is a function of qpos, which is left untouched: the goal state
        # is only consistent in the tcp_pose/tcp_to_goal blocks that eval reads.
        _set_pos(goal, lay, "tcp_pose", init_state[lay["goal_pos"]])
        goal[lay["tcp_to_goal_pos"]] = 0.0


class StackCube(ManiSkillTask):
    env_id = "StackCube-v1"
    control_mode = "pd_ee_delta_pose"
    action_dim = 7
    layout = _layout(
        qpos=9,
        qvel=9,
        tcp_pose=7,
        cubeA_pose=7,
        cubeB_pose=7,
        tcp_to_cubeA_pos=3,
        tcp_to_cubeB_pos=3,
        cubeA_to_cubeB_pos=3,
    )  # 48 dims
    #: xy / z tolerances of "cube A rests on cube B".
    XY_TOL = 0.005
    Z_TOL = 0.005

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """cube A rests on cube B. Upstream also requires cube A static and
        released; neither its velocity nor the grasp flag is in the state, so the
        arm-static test stands in for both. Deviation: docs/envs/maniskill.md."""
        lay = self.layout
        a = _pos(cur_state, lay, "cubeA_pose")
        offset = a - _pos(cur_state, lay, "cubeB_pose")
        xy_ok = (
            float(np.linalg.norm(offset[:2]))
            <= np.hypot(CUBE_HALF_SIZE, CUBE_HALF_SIZE) + self.XY_TOL
        )
        z_ok = abs(float(offset[2]) - 2 * CUBE_HALF_SIZE) <= self.Z_TOL
        success = xy_ok and z_ok and _is_arm_static(cur_state, lay)
        state_dist = float(np.linalg.norm(a - _pos(goal_state, lay, "cubeA_pose")))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _extra_state(self, base: Any) -> list[np.ndarray]:
        tcp_pose = as_numpy(base.agent.tcp.pose.raw_pose)
        tcp_p = tcp_pose[:3]
        a = _pose7(base.cubeA)
        b = _pose7(base.cubeB)
        return [tcp_pose, a, b, a[:3] - tcp_p, b[:3] - tcp_p, b[:3] - a[:3]]

    def _restore_actors(self, base: Any, state: np.ndarray) -> None:
        lay = self.layout
        _set_actor(base.cubeA, state[lay["cubeA_pose"]])
        _set_actor(base.cubeB, state[lay["cubeB_pose"]])

    def _set_goal(self, goal: np.ndarray, init_state: np.ndarray) -> None:
        lay = self.layout
        b = _pos(init_state, lay, "cubeB_pose")
        _set_pos(goal, lay, "cubeA_pose", b + np.array([0.0, 0.0, 2 * CUBE_HALF_SIZE]))
        goal[lay["tcp_to_cubeA_pos"]] = _pos(goal, lay, "cubeA_pose") - _pos(goal, lay, "tcp_pose")
        goal[lay["cubeA_to_cubeB_pos"]] = b - _pos(goal, lay, "cubeA_pose")


#: Keyed by registry env name. State dims (42/42/54/35/45/35/39/31/48) match the
#: collections' last live column; ``ManiSkillDataset`` re-checks on every load.
TASKS: dict[str, ManiSkillTask] = {
    "maniskill_pickcube": PickCube(),
    "maniskill_pickcube_pose": PickCubePose(),
    "maniskill_pokecube": PokeCube(),
    "maniskill_pushcube": PushCube(),
    "maniskill_pickbanana": PickBanana(),
    "maniskill_pullcube": PullCube(),
    "maniskill_pullcubetool": PullCubeTool(),
    "maniskill_reach": Reach(),
    "maniskill_stackcube": StackCube(),
}

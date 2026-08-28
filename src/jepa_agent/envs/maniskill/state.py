"""ManiSkill3 tabletop state vectors: layouts, success criteria, goal derivation.

Deliberately simulator-free (numpy only) so ``eval_state`` stays a pure
function — TD-MPC2's sparse reward calls it inside dataloader workers, where
booting SAPIEN would be prohibitive.

The state vector is the task's ManiSkill ``state`` observation: ``qpos`` (9) +
``qvel`` (9) + the task's ``_get_obs_extra`` entries in insertion order. The
layouts below mirror ManiSkill 3.0.1 sources and are verified against the
mmbench2 data by ``tests/data/test_maniskill_dataset.py``; poses are
``[xyz, quat wxyz]`` as in SAPIEN's ``raw_pose``.

Success criteria are science constants transcribed from each task's
``evaluate()`` (see docs/envs/maniskill.md); thresholds live here, not in
configs.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult

#: ManiSkill pads Panda qvel with 2 gripper-finger dims; is_static ignores them.
_ARM_JOINTS = 7

#: PickCube-v1: cube center within this distance of the goal site.
PICK_GOAL_THRESH = 0.025
#: PushCube-v1: cube xy within this radius of the goal region center.
PUSH_GOAL_RADIUS = 0.1
#: PushCube-v1: cube must stay on the table — z below half_size (0.02) + 5e-3.
PUSH_MAX_CUBE_Z = 0.025
#: PokeCube-v1: cube xy within this radius of the goal region center.
POKE_GOAL_RADIUS = 0.05
#: Panda is_static threshold on arm-joint velocities.
STATIC_QVEL_THRESH = 0.2
#: PullCube-v1: cube xy within this radius of the goal region center.
PULL_GOAL_RADIUS = 0.1
#: PullCubeTool-v1: cube xy within this distance of the robot base.
PULL_TOOL_BASE_RADIUS = 0.6
#: Panda root xy in every tabletop scene (``TableSceneBuilder`` places the robot
#: at (-0.615, 0, 0)); PullCubeTool measures success from it and the base is
#: not part of the state vector.
PANDA_BASE_XY = np.array([-0.615, 0.0])
#: StackCube-v1: both cubes' half size; xy / z tolerances of "A rests on B".
STACK_CUBE_HALF = 0.02
STACK_XY_TOL = 0.005
STACK_Z_TOL = 0.005


def _layout(**spans: int) -> Mapping[str, slice]:
    """Build contiguous named slices from ordered span widths."""
    layout, start = {}, 0
    for name, width in spans.items():
        layout[name] = slice(start, start + width)
        start += width
    return MappingProxyType(layout)


PICK_CUBE_LAYOUT = _layout(
    qpos=9,
    qvel=9,
    is_grasped=1,
    tcp_pose=7,
    goal_pos=3,
    obj_pose=7,
    tcp_to_obj_pos=3,
    obj_to_goal_pos=3,
)  # 42 dims
POKE_CUBE_LAYOUT = _layout(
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
PUSH_CUBE_LAYOUT = _layout(qpos=9, qvel=9, tcp_pose=7, goal_pos=3, obj_pose=7)  # 35 dims
PICK_YCB_LAYOUT = _layout(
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
PULL_CUBE_LAYOUT = _layout(qpos=9, qvel=9, tcp_pose=7, goal_pos=3, obj_pose=7)  # 35 dims
PULL_CUBE_TOOL_LAYOUT = _layout(qpos=9, qvel=9, tcp_pose=7, cube_pose=7, tool_pose=7)  # 39 dims
REACH_LAYOUT = _layout(qpos=9, qvel=9, tcp_pose=7, goal_pos=3, tcp_to_goal_pos=3)  # 31 dims
STACK_CUBE_LAYOUT = _layout(
    qpos=9,
    qvel=9,
    tcp_pose=7,
    cubeA_pose=7,
    cubeB_pose=7,
    tcp_to_cubeA_pos=3,
    tcp_to_cubeB_pos=3,
    cubeA_to_cubeB_pos=3,
)  # 48 dims


def state_dim(layout: Mapping[str, slice]) -> int:
    return max(s.stop for s in layout.values())


def _is_arm_static(state: np.ndarray, layout: Mapping[str, slice]) -> bool:
    qvel = state[layout["qvel"]]
    return bool(np.max(np.abs(qvel[:_ARM_JOINTS])) <= STATIC_QVEL_THRESH)


def _pos(state: np.ndarray, layout: Mapping[str, slice], key: str) -> np.ndarray:
    """Leading xyz of a pose or position block."""
    s = layout[key]
    return state[s.start : s.start + 3]


def eval_pick_cube(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PickCube-v1 ``evaluate()``: cube at the goal site and the arm static.

    The goal site travels inside the state (``goal_pos``/``obj_to_goal_pos``),
    so success reads ``cur_state`` alone; ``goal_state`` only feeds metrics.
    """
    lay = PICK_CUBE_LAYOUT
    obj_to_goal = float(np.linalg.norm(cur_state[lay["obj_to_goal_pos"]]))
    success = obj_to_goal <= PICK_GOAL_THRESH and _is_arm_static(cur_state, lay)
    state_dist = float(
        np.linalg.norm(_pos(cur_state, lay, "obj_pose") - _pos(goal_state, lay, "obj_pose"))
    )
    return EvalResult(success=success, metrics={"state_dist": state_dist})


def eval_push_cube(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PushCube-v1 ``evaluate()``: cube xy inside the goal region, still on the table."""
    lay = PUSH_CUBE_LAYOUT
    obj = _pos(cur_state, lay, "obj_pose")
    goal = cur_state[lay["goal_pos"]]
    xy_dist = float(np.linalg.norm(obj[:2] - goal[:2]))
    success = xy_dist < PUSH_GOAL_RADIUS and obj[2] < PUSH_MAX_CUBE_Z
    state_dist = float(np.linalg.norm(obj - _pos(goal_state, lay, "obj_pose")))
    return EvalResult(success=success, metrics={"state_dist": state_dist})


def eval_poke_cube(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PokeCube-v1 ``evaluate()``: cube xy inside the goal region and the arm static.

    The goal region center is not in the obs, but ``cube_to_goal_pos`` is —
    success reads that relative vector directly.
    """
    lay = POKE_CUBE_LAYOUT
    xy_dist = float(np.linalg.norm(cur_state[lay["cube_to_goal_pos"]][:2]))
    success = xy_dist < POKE_GOAL_RADIUS and _is_arm_static(cur_state, lay)
    state_dist = float(
        np.linalg.norm(_pos(cur_state, lay, "cube_pose") - _pos(goal_state, lay, "cube_pose"))
    )
    return EvalResult(success=success, metrics={"state_dist": state_dist})


def eval_pick_ycb(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PickSingleYCB-v1 ``evaluate()``: object at the goal site and the arm static."""
    lay = PICK_YCB_LAYOUT
    obj_to_goal = float(np.linalg.norm(cur_state[lay["obj_to_goal_pos"]]))
    success = obj_to_goal <= PICK_GOAL_THRESH and _is_arm_static(cur_state, lay)
    state_dist = float(
        np.linalg.norm(_pos(cur_state, lay, "obj_pose") - _pos(goal_state, lay, "obj_pose"))
    )
    return EvalResult(success=success, metrics={"state_dist": state_dist})


def eval_pull_cube(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PullCube-v1 ``evaluate()``: cube xy inside the goal region (no height check)."""
    lay = PULL_CUBE_LAYOUT
    obj = _pos(cur_state, lay, "obj_pose")
    xy_dist = float(np.linalg.norm(obj[:2] - cur_state[lay["goal_pos"]][:2]))
    state_dist = float(np.linalg.norm(obj - _pos(goal_state, lay, "obj_pose")))
    return EvalResult(success=xy_dist < PULL_GOAL_RADIUS, metrics={"state_dist": state_dist})


def eval_pull_cube_tool(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """PullCubeTool-v1 ``evaluate()``: cube pulled to within 0.6 m (xy) of the robot base.

    The base is not observed; it is the scene constant :data:`PANDA_BASE_XY`.
    """
    lay = PULL_CUBE_TOOL_LAYOUT
    cube = _pos(cur_state, lay, "cube_pose")
    base_dist = float(np.linalg.norm(cube[:2] - PANDA_BASE_XY))
    state_dist = float(np.linalg.norm(cube - _pos(goal_state, lay, "cube_pose")))
    return EvalResult(success=base_dist < PULL_TOOL_BASE_RADIUS, metrics={"state_dist": state_dist})


def eval_reach(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """mmbench2 Reach-v1 ``evaluate()``: TCP within the goal site's radius."""
    lay = REACH_LAYOUT
    tcp_to_goal = float(np.linalg.norm(cur_state[lay["tcp_to_goal_pos"]]))
    state_dist = float(
        np.linalg.norm(_pos(cur_state, lay, "tcp_pose") - _pos(goal_state, lay, "tcp_pose"))
    )
    return EvalResult(success=tcp_to_goal <= PICK_GOAL_THRESH, metrics={"state_dist": state_dist})


def eval_stack_cube(goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
    """StackCube-v1 ``evaluate()``: cube A rests on cube B.

    Upstream also requires cube A static and released; neither its velocity nor
    the grasp flag is in the state, so the arm-static test stands in for both
    (a released, resting cube under a still arm). Deviation documented in
    docs/envs/maniskill.md.
    """
    lay = STACK_CUBE_LAYOUT
    a = _pos(cur_state, lay, "cubeA_pose")
    offset = a - _pos(cur_state, lay, "cubeB_pose")
    xy_ok = (
        float(np.linalg.norm(offset[:2]))
        <= np.hypot(STACK_CUBE_HALF, STACK_CUBE_HALF) + STACK_XY_TOL
    )
    z_ok = abs(float(offset[2]) - 2 * STACK_CUBE_HALF) <= STACK_Z_TOL
    success = xy_ok and z_ok and _is_arm_static(cur_state, lay)
    state_dist = float(np.linalg.norm(a - _pos(goal_state, lay, "cubeA_pose")))
    return EvalResult(success=success, metrics={"state_dist": state_dist})


def _set_pos(vec: np.ndarray, layout: Mapping[str, slice], key: str, xyz: np.ndarray) -> None:
    s = layout[key]
    vec[s.start : s.start + 3] = xyz


def goal_state_from_init(task_key: str, init_state: np.ndarray) -> np.ndarray:
    """Derive a success state from an initial state: the object at the goal,
    everything else (arm pose, goal location) kept; velocities zeroed."""
    spec = TASKS[task_key]
    lay = spec.layout
    goal = init_state.copy()
    goal[lay["qvel"]] = 0.0
    if task_key == "maniskill_pokecube":
        # goal region center = cube position + cube_to_goal_pos (z stays on the table)
        target = _pos(init_state, lay, "cube_pose") + init_state[lay["cube_to_goal_pos"]]
        target[2] = _pos(init_state, lay, "cube_pose")[2]
        _set_pos(goal, lay, "cube_pose", target)
        goal[lay["cube_to_goal_pos"]] = 0.0
        goal[lay["peg_to_cube_pos"]] = _pos(goal, lay, "cube_pose") - _pos(goal, lay, "peg_pose")
        goal[lay["peghead_to_cube_pos"]] = goal[lay["peg_to_cube_pos"]]
    elif task_key in ("maniskill_pickcube", "maniskill_pickbanana"):
        _set_pos(goal, lay, "obj_pose", init_state[lay["goal_pos"]])
        goal[lay["obj_to_goal_pos"]] = 0.0
        goal[lay["tcp_to_obj_pos"]] = _pos(goal, lay, "obj_pose") - _pos(goal, lay, "tcp_pose")
    elif task_key in ("maniskill_pushcube", "maniskill_pullcube"):
        # cube at the goal region, resting on the table
        target = init_state[lay["goal_pos"]].copy()
        target[2] = STACK_CUBE_HALF  # Push/PullCube-v1 cube_half_size
        _set_pos(goal, lay, "obj_pose", target)
    elif task_key == "maniskill_pullcubetool":
        # cube pulled to 0.3 m in front of the base, same lateral offset and height
        target = _pos(init_state, lay, "cube_pose").copy()
        target[0] = PANDA_BASE_XY[0] + 0.3
        _set_pos(goal, lay, "cube_pose", target)
    elif task_key == "maniskill_reach":
        # The TCP is a function of qpos, which is left untouched: the goal state
        # is only consistent in the tcp_pose/tcp_to_goal blocks that eval reads.
        _set_pos(goal, lay, "tcp_pose", init_state[lay["goal_pos"]])
        goal[lay["tcp_to_goal_pos"]] = 0.0
    elif task_key == "maniskill_stackcube":
        b = _pos(init_state, lay, "cubeB_pose")
        _set_pos(goal, lay, "cubeA_pose", b + np.array([0.0, 0.0, 2 * STACK_CUBE_HALF]))
        goal[lay["tcp_to_cubeA_pos"]] = _pos(goal, lay, "cubeA_pose") - _pos(goal, lay, "tcp_pose")
        goal[lay["cubeA_to_cubeB_pos"]] = b - _pos(goal, lay, "cubeA_pose")
    else:
        raise ValueError(f"No goal derivation for {task_key!r}")
    return goal


class TaskSpec:
    """Static description of one ManiSkill task as this repo consumes it."""

    def __init__(
        self,
        env_id: str,
        control_mode: str,
        action_dim: int,
        layout: Mapping[str, slice],
        eval_fn: Any,
        model_id: str | None = None,
    ) -> None:
        self.env_id = env_id
        self.control_mode = control_mode
        self.action_dim = action_dim
        self.layout = layout
        self.state_dim = state_dim(layout)
        self.eval_fn = eval_fn
        #: YCB model pinned into ``all_model_ids`` (PickSingleYCB-v1), else None.
        self.model_id = model_id


#: Keyed by registry env name. Control modes and action dims match mmbench2's
#: ``MANISKILL_TASKS`` / ``tasks.json`` (pick-cube and reach: ``pd_ee_delta_pos``
#: 4d; all others ``pd_ee_delta_pose`` 7d) and are pinned by the data: the expert
#: split's 16-dim actions are exactly zero past the real width and saturate at
#: ±1 within it. ``ManiSkillDataset`` re-checks that invariant on every load.
#: State dims (42/54/35/45/35/39/31/48) match the collections' last live column.
TASKS: dict[str, TaskSpec] = {
    "maniskill_pickcube": TaskSpec(
        env_id="PickCube-v1",
        control_mode="pd_ee_delta_pos",
        action_dim=4,
        layout=PICK_CUBE_LAYOUT,
        eval_fn=eval_pick_cube,
    ),
    "maniskill_pokecube": TaskSpec(
        env_id="PokeCube-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=POKE_CUBE_LAYOUT,
        eval_fn=eval_poke_cube,
    ),
    "maniskill_pushcube": TaskSpec(
        env_id="PushCube-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=PUSH_CUBE_LAYOUT,
        eval_fn=eval_push_cube,
    ),
    "maniskill_pickbanana": TaskSpec(
        env_id="PickSingleYCB-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=PICK_YCB_LAYOUT,
        eval_fn=eval_pick_ycb,
        model_id="011_banana",
    ),
    "maniskill_pullcube": TaskSpec(
        env_id="PullCube-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=PULL_CUBE_LAYOUT,
        eval_fn=eval_pull_cube,
    ),
    "maniskill_pullcubetool": TaskSpec(
        env_id="PullCubeTool-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=PULL_CUBE_TOOL_LAYOUT,
        eval_fn=eval_pull_cube_tool,
    ),
    "maniskill_reach": TaskSpec(
        env_id="Reach-v1",  # mmbench2's task, vendored in envs/maniskill/tasks.py
        control_mode="pd_ee_delta_pos",
        action_dim=4,
        layout=REACH_LAYOUT,
        eval_fn=eval_reach,
    ),
    "maniskill_stackcube": TaskSpec(
        env_id="StackCube-v1",
        control_mode="pd_ee_delta_pose",
        action_dim=7,
        layout=STACK_CUBE_LAYOUT,
        eval_fn=eval_stack_cube,
    ),
}

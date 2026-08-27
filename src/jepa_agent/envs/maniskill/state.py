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


def goal_state_from_init(task_key: str, init_state: np.ndarray) -> np.ndarray:
    """Derive a success state from an initial state: the object at the goal,
    everything else (arm pose, goal location) kept; velocities zeroed."""
    spec = TASKS[task_key]
    lay = spec.layout
    goal = init_state.copy()
    goal[lay["qvel"]] = 0.0
    obj_key = "cube_pose" if "cube_pose" in lay else "obj_pose"
    if task_key == "maniskill_pokecube":
        # goal region center = cube position + cube_to_goal_pos (z stays on the table)
        target = _pos(init_state, lay, "cube_pose") + init_state[lay["cube_to_goal_pos"]]
        target[2] = _pos(init_state, lay, "cube_pose")[2]
        goal[lay[obj_key].start : lay[obj_key].start + 3] = target
        goal[lay["cube_to_goal_pos"]] = 0.0
        goal[lay["peg_to_cube_pos"]] = _pos(goal, lay, "cube_pose") - _pos(goal, lay, "peg_pose")
        goal[lay["peghead_to_cube_pos"]] = goal[lay["peg_to_cube_pos"]]
    elif task_key == "maniskill_pickcube":
        goal[lay[obj_key].start : lay[obj_key].start + 3] = init_state[lay["goal_pos"]]
        goal[lay["obj_to_goal_pos"]] = 0.0
        goal[lay["tcp_to_obj_pos"]] = _pos(goal, lay, "obj_pose") - _pos(goal, lay, "tcp_pose")
    else:  # maniskill_pushcube: cube at the goal region, resting on the table
        target = init_state[lay["goal_pos"]].copy()
        target[2] = 0.02  # PushCube-v1 cube_half_size
        goal[lay[obj_key].start : lay[obj_key].start + 3] = target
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
    ) -> None:
        self.env_id = env_id
        self.control_mode = control_mode
        self.action_dim = action_dim
        self.layout = layout
        self.state_dim = state_dim(layout)
        self.eval_fn = eval_fn


#: Keyed by registry env name. Control modes and action dims match mmbench2's
#: ``MANISKILL_TASKS`` / ``tasks.json`` (pick: ``pd_ee_delta_pos`` 4d; poke and
#: push: ``pd_ee_delta_pose`` 7d) and are pinned by the data: the expert split's
#: 16-dim actions are exactly zero past the real width and saturate at ±1 within
#: it. ``ManiSkillDataset`` re-checks that invariant on every load.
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
}

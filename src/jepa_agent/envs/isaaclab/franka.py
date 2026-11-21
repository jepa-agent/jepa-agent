# Franka setup, gains and tool weld from Newton's Franka cable examples
# (Apache-2.0, The Newton Developers), whose gains mirror IsaacLab's
# FRANKA_PANDA_HIGH_PD_CFG.
"""The arm half of a Newton scene: the FR3, its gains, and the welded push tool.

Split from :mod:`jepa_agent.envs.isaaclab.scene` so a task that wants the arm in a
different pose — or in its own model, as the IK solver does — can emit it without
dragging in the solver stack. Needs Newton and Warp; nothing in an ``AgentEnv``'s
pure surface imports this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import newton
import newton.utils
import numpy as np
import warp as wp

from jepa_agent.envs.isaaclab.config import (
    CONTACT_GAP,
    CONTACT_KD,
    CONTACT_KE,
    CONTACT_MARGIN,
    CONTACT_MU,
    IsaacLabSceneConfig,
)

FRANKA_HOME = (
    0.0,
    -0.3,
    0.0,
    -2.2,
    0.0,
    1.95,
    0.785,
    0.0,
    0.0,
)
"""Home configuration: 7 arm joints + 2 fingers. The fingers are commanded shut —
the tool does the pushing, and open fingers would drag through the object."""

HAND_TO_FINGERTIP = 0.1034
"""Distance [m] from the ``fr3_hand`` body frame to the fingertips, along local +Z."""

TOOL_COLOR = (0.85, 0.25, 0.2)
"""Red, so the tool never reads as part of what it is pushing."""


def identity_quat() -> Any:
    """Identity rotation as a Warp float32 quaternion.

    Both spellings Warp offers trip over their own stubs while working fine at
    runtime: ``wp.quat_identity()`` is generic and its ``dtype`` type-var rejects
    every concrete float type, and ``wp.quatf`` is declared as taking
    ``wp.float32`` scalars rather than Python floats. Wrapping it once keeps that
    workaround in a single place instead of at each of its call sites.
    """
    return wp.quatf(0.0, 0.0, 0.0, 1.0)  # type: ignore[call-overload]


def quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate ``vec`` by the ``(x, y, z, w)`` quaternion ``quat``."""
    axis, w = np.asarray(quat[:3], dtype=np.float64), float(quat[3])
    return vec + 2.0 * w * np.cross(axis, vec) + 2.0 * np.cross(axis, np.cross(axis, vec))


def label_index(labels: list[str], suffix: str) -> int:
    for index, label in enumerate(labels):
        if label.endswith(suffix):
            return index
    raise ValueError(f"no label ending in {suffix!r}; have {labels}")


def tool_down_quat(yaw: float) -> np.ndarray:
    """Tool-pointing-down orientation with the wrist yawed by ``yaw`` [rad].

    ``Rz(yaw) * Rx(pi)``: the hand's local +Z (the tool axis) flips to world -Z.
    A round stick does not care geometrically, but yawing keeps the wrist trailing
    the sweep instead of folding the elbow into the table.
    """
    half = 0.5 * float(yaw)
    # Rz(yaw) = (0, 0, sin, cos); Rx(pi) = (1, 0, 0, 0). Hamilton product of the two.
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float64)


def add_franka(builder: Any, table_height: float) -> None:
    """Add the fixed-base FR3 at the table origin, seeded at the home pose.

    Bare: no gains, no tool. The IK model wants exactly this and nothing else, so
    that its joint coordinates line up with the simulated model's.
    """
    urdf = newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf"
    builder.add_urdf(
        str(urdf),
        xform=wp.transform(wp.vec3(0.0, 0.0, table_height), identity_quat()),
        floating=False,
        enable_self_collisions=False,
        parse_visuals_as_colliders=False,
        force_show_colliders=False,
    )
    builder.joint_q[: len(FRANKA_HOME)] = list(FRANKA_HOME)
    builder.joint_target_q[: len(FRANKA_HOME)] = list(FRANKA_HOME)


@dataclass(frozen=True)
class FrankaLayout:
    """Where :func:`emit_arm` put everything, in template-local indices."""

    bodies: list[int]
    joints: list[int]
    shapes: list[int]
    hand_body: int
    gripper_bodies: list[int]
    tool_tip_offset: float
    """Distance [m] from the hand body frame to the tool tip, along local +Z."""


def emit_arm(builder: Any, cfg: IsaacLabSceneConfig) -> FrankaLayout:
    """Emit the arm, its controller gains and the welded push tool into ``builder``.

    Added before the manipulated object so the arm's joint coordinates come first
    within a world, which is what lets the IK model's ``joint_q`` slice straight
    off the front of the simulated model's.
    """
    add_franka(builder, cfg.table_height)
    bodies = list(range(builder.body_count))
    joints = list(range(builder.joint_count))

    # IsaacLab FRANKA_PANDA_HIGH_PD_CFG gains; stiff, low-effort fingers.
    builder.joint_target_ke[:7] = [400.0] * 7
    builder.joint_target_kd[:7] = [80.0] * 7
    builder.joint_target_ke[7:9] = [1000.0, 1000.0]
    builder.joint_target_kd[7:9] = [100.0, 100.0]
    builder.joint_effort_limit[:4] = [87.0] * 4
    builder.joint_effort_limit[4:7] = [12.0] * 3
    builder.joint_effort_limit[7:9] = [1500.0, 1500.0]
    builder.joint_armature[:7] = [1.0e-3] * 7
    builder.joint_armature[7:9] = [0.0, 0.0]

    # Full gravity compensation, so the position-controlled arm does not sag
    # away from the IK solution while sweeping.
    gravcomp = builder.custom_attributes["mujoco:gravcomp"]
    if gravcomp.values is None:
        gravcomp.values = {}
    for body in bodies:
        gravcomp.values[body] = 1.0

    # --- push tool, welded to the hand body past the closed fingers ---
    hand_body = label_index(builder.body_label, "fr3_hand")
    half_tool = 0.5 * cfg.tool_length
    builder.add_shape_capsule(
        hand_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, HAND_TO_FINGERTIP + half_tool), identity_quat()),
        radius=cfg.tool_radius,
        half_height=half_tool,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=1000.0,
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=CONTACT_MU,
            margin=CONTACT_MARGIN,
            gap=CONTACT_GAP,
        ),
        color=TOOL_COLOR,
        label="push_tool",
    )

    # Hand and fingers carry the tool; they are what the object's solver must see.
    gripper_bodies = [
        body
        for body in bodies
        if "hand" in builder.body_label[body] or "finger" in builder.body_label[body]
    ]
    if not gripper_bodies:
        raise RuntimeError("could not locate the Franka hand/finger bodies")

    return FrankaLayout(
        bodies=bodies,
        joints=joints,
        shapes=list(range(builder.shape_count)),
        hand_body=hand_body,
        gripper_bodies=gripper_bodies,
        tool_tip_offset=HAND_TO_FINGERTIP + cfg.tool_length,
    )

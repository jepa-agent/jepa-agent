# Rope scene on NVIDIA Newton, adapted from DINO-WM's env/deformable_env (MIT);
# rope models and solver settings from Newton's Franka cable examples
# (The Newton Developers, Apache-2.0).
"""The rope, as an object inside a :class:`~jepa_agent.envs.newton.scene.NewtonScene`.

The arm, the tool, the solvers, the IK, the cameras and the push primitive all
live in the base class. What is here is the rope itself:

- **chain** (``mujoco_chain`` / ``xpbd_chain``) — ``rope_segments`` rigid capsule
  links on hinges off a planar root, 14 DOF.
- **cable** (``vbd_cable``) — a Cosserat rod (:class:`newton.Rod`, ``add_rod``)
  with stretch, shear, bend and twist stiffness.

...plus which solver advances it. ``mujoco_chain`` hands the rope's articulation
to the solver already running the arm, so there is one solver and no coupling;
the other two run a second solver (XPBD or VBD) that the base couples with ADMM.

The :class:`AgentEnv` surface lives in
:mod:`jepa_agent.envs.newton.rope.wrapper` — nothing here knows about episodes,
goals or observation dicts.

Provenance: the solver/IK/coupling arrangement and its tuned constants follow
Newton's Franka cable examples (Apache-2.0, The Newton Developers), whose cable
settings in turn mirror IsaacLab's ``franka_cable_env_cfg``.
"""

from __future__ import annotations

import math
from typing import Any

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverVBD, SolverXPBD

from jepa_agent.envs.newton.config import CONTACT_GAP
from jepa_agent.envs.newton.franka import identity_quat
from jepa_agent.envs.newton.rope import state as rope_state_mod
from jepa_agent.envs.newton.rope.config import RopeSceneConfig
from jepa_agent.envs.newton.scene import NewtonScene

ROPE_COLOR = (0.15, 0.35, 0.75)
"""Rope colour; the tool is red so the two never read as one object."""


class RopeScene(NewtonScene):
    """One Newton model: table, Franka with a push tool, and a rope."""

    def __init__(self, cfg: RopeSceneConfig | None = None, device: str | None = None) -> None:
        self.cfg: RopeSceneConfig = cfg or RopeSceneConfig()
        super().__init__(self.cfg, device=device)

    # -- the rope ---------------------------------------------------------------

    def rest_height(self) -> float:
        """Height [m] of a rope segment's frame when the rope lies at rest.

        One radius clears the table, and contacts engage at ``CONTACT_GAP``, so a
        resting rope floats that much higher. Building both models at this height
        rather than at ``table + radius`` means the cable starts where it would
        settle anyway, and the chain's planar root does not spend the episode
        fighting the table's contact force (measured before: 2 mm of links being
        pushed up against the joint constraint).
        """
        return self.cfg.table_height + self.cfg.rope_radius + CONTACT_GAP

    def _rope_axis(self) -> tuple[np.ndarray, np.ndarray]:
        """Start point and unit direction of the straight build rope."""
        cfg = self.cfg
        direction = np.array([math.cos(cfg.rope_yaw), math.sin(cfg.rope_yaw), 0.0])
        centre = np.array([cfg.rope_center[0], cfg.rope_center[1], self.rest_height()])
        return centre - 0.5 * cfg.rope_length * direction, direction

    def _register_object_attributes(self, builder: Any) -> None:
        if self.cfg.rope_model == "vbd_cable":
            SolverVBD.register_custom_attributes(builder)

    def _emit_object(self, builder: Any) -> None:
        if self.cfg.rope_model == "vbd_cable":
            self._emit_vbd_cable(builder)
        else:
            # mujoco_chain and xpbd_chain are the same articulated rope; they
            # differ only in which solver advances it.
            self._emit_chain(builder)

    def _emit_vbd_cable(self, builder: Any) -> None:
        """The rope as a Cosserat rod: real stretch, bend and twist stiffness."""
        cfg = self.cfg
        start, direction = self._rope_axis()
        rod = newton.Rod.create_straight(
            start=wp.vec3(*start.tolist()),
            direction=wp.vec3(*direction.tolist()),
            length=cfg.rope_length,
            segment_count=cfg.rope_segments,
            twist_total=0.0,
            radius=cfg.rope_radius,
        )
        builder.add_rod(
            rod=rod,
            # "com", not the reference's "start": the chain's link frames sit at
            # link centres, and both models must mean the same thing by a state
            # entry for the A/B comparison (and one Chamfer metric) to be honest.
            body_frame_origin="com",
            cfg=self.object_shape_cfg(cfg.cable_density),
            stretch_stiffness=cfg.cable_stretch_stiffness,
            stretch_damping=cfg.cable_stretch_damping,
            bend_stiffness=cfg.cable_bend_stiffness,
            bend_damping=cfg.cable_bend_damping_ratio * cfg.cable_bend_stiffness,
            color=ROPE_COLOR,
            label="vbd_cable",
        )

    def _emit_chain(self, builder: Any) -> None:
        """The rope as rigid capsule links, constrained to the table plane.

        14 DOF: a planar root (x, y, yaw) plus one hinge per interior joint. The
        rope is strictly 2D — it cannot lift, flip, twist or buckle out of plane —
        which is the task's actual dimensionality (planar pushing, Chamfer scored
        on positions, near-overhead camera) and removes the fold-onto-itself
        failure that out-of-plane freedom allowed. Inextensible by construction.

        Replaces a free root plus ball joints, which cost 39 DOF and, worse, gave
        no bending-stiffness or bend-limit knob: revolute joints have both.
        """
        cfg = self.cfg
        start, direction = self._rope_axis()
        segment_length = cfg.rope_length / cfg.rope_segments
        half_segment = 0.5 * segment_length
        # Capsules abut end-to-end at ``half_segment - radius``; extend them by
        # ``chain_capsule_overlap`` radii so the rope reads as one tube rather
        # than a string of beads. Guard the degenerate case, where a segment
        # shorter than its own diameter would give a negative height.
        half_height = max(
            0.25 * cfg.rope_radius,
            half_segment - (1.0 - cfg.chain_capsule_overlap) * cfg.rope_radius,
        )
        # Newton capsules run along local +Z; rotate so they lie along the chain.
        capsule_rot = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi)
        shape_cfg = self.object_shape_cfg(cfg.chain_density)
        dof = newton.ModelBuilder.JointDofConfig

        bodies: list[int] = []
        joints: list[int] = []
        for segment in range(cfg.rope_segments):
            centre = start + direction * ((segment + 0.5) * segment_length)
            # This xform is the intended pose, but it does not set one: an
            # articulated body's pose comes from forward kinematics over the
            # joint coordinates, which the root seeds below.
            body = builder.add_link(
                xform=wp.transform(wp.vec3(*centre.tolist()), identity_quat()),
                label=f"rope_link_{segment}",
            )
            builder.add_shape_capsule(
                body,
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), capsule_rot),
                radius=cfg.rope_radius,
                half_height=half_height,
                cfg=shape_cfg,
                color=ROPE_COLOR,
                label=f"rope_capsule_{segment}",
            )
            bodies.append(body)
            if segment == 0:
                # Planar root: slide in x/y and yaw about z, at the rope's rest
                # height. Its linear axes carry the friction the table no longer
                # supplies (see chain_slide_friction).
                joints.append(
                    builder.add_joint_d6(
                        -1,
                        body,
                        parent_xform=wp.transform(
                            wp.vec3(0.0, 0.0, float(start[2])), identity_quat()
                        ),
                        linear_axes=[
                            dof(
                                axis=axis,
                                friction=cfg.chain_slide_friction,
                                damping=cfg.chain_slide_damping,
                            )
                            for axis in (newton.Axis.X, newton.Axis.Y)
                        ],
                        angular_axes=[dof(axis=newton.Axis.Z, friction=cfg.chain_joint_friction)],
                        label="rope_root",
                    )
                )
                # Seed the root's three coordinates (x, y, yaw). Without this they
                # default to zero and forward kinematics builds the whole chain at
                # the joint frame along world +X, silently ignoring both
                # ``rope_center`` and ``rope_yaw`` — the link xforms above do not
                # place an articulated body.
                builder.joint_q[-3:] = [float(centre[0]), float(centre[1]), float(cfg.rope_yaw)]
                continue
            joints.append(
                builder.add_joint_revolute(
                    bodies[segment - 1],
                    body,
                    # World +Z while the rope stays planar, which the root enforces.
                    axis=newton.Axis.Z,
                    parent_xform=wp.transform(wp.vec3(half_segment, 0.0, 0.0), identity_quat()),
                    child_xform=wp.transform(wp.vec3(-half_segment, 0.0, 0.0), identity_quat()),
                    target_pos=0.0,
                    target_ke=cfg.chain_bend_stiffness,
                    target_kd=cfg.chain_bend_damping,
                    limit_lower=-cfg.chain_bend_limit,
                    limit_upper=cfg.chain_bend_limit,
                    friction=cfg.chain_joint_friction,
                    # Neighbours always overlap; without this they fight each other.
                    collision_filter_parent=True,
                    label=f"rope_joint_{segment - 1}_{segment}",
                )
            )
        builder.add_articulation(joints, label="rope_chain")

    # -- solver hooks -----------------------------------------------------------

    def _object_solver(self) -> Any:
        """``None`` for ``mujoco_chain``: the rope rides the arm's own solver."""
        cfg = self.cfg
        if cfg.rope_model == "mujoco_chain":
            return None
        if cfg.rope_model == "vbd_cable":
            return lambda model: SolverVBD(
                model=model,
                iterations=cfg.vbd_iterations,
                rigid_compliant_alm=True,
                rigid_contact_history=False,
            )
        return lambda model: SolverXPBD(
            model=model,
            iterations=cfg.xpbd_iterations,
            joint_linear_relaxation=cfg.xpbd_joint_linear_relaxation,
            joint_angular_relaxation=cfg.xpbd_joint_angular_relaxation,
            angular_damping=0.02,
        )

    def _mujoco_budget_per_world(self) -> int:
        # mujoco_chain puts the rope in the arm's model too, so its budget has to
        # track rope_segments: at 48 segments a fixed 256 overflowed ("Number of
        # Newton contacts exceeded MJWarp limit").
        if self.cfg.rope_model != "mujoco_chain":
            return super()._mujoco_budget_per_world()
        return 32 + 4 * self.cfg.rope_segments

    # -- state ------------------------------------------------------------------

    def rope_state(self) -> np.ndarray:
        """Every world's rope state: ``(world_count, rope_segments * 7)``."""
        return np.stack([rope_state_mod.pack(world) for world in self.object_poses()])

    def reset(self, rope_state: np.ndarray | None = None) -> None:
        """Home every arm and put each world's rope at its given state.

        ``rope_state`` is ``(world_count, rope_segments * 7)``, or ``None`` to
        restore every rope to its build pose.
        """
        poses = None
        if rope_state is not None:
            states = np.asarray(rope_state, dtype=np.float32)
            if states.ndim == 1:
                states = states[None]
            if len(states) != self.world_count:
                raise ValueError(
                    f"rope state has {len(states)} worlds, scene has {self.world_count}"
                )
            poses = np.stack([rope_state_mod.unpack(world) for world in states])
            if poses.shape[1] != self._object_bodies_by_world.shape[1]:
                raise ValueError(
                    f"rope state has {poses.shape[1]} segments, scene has "
                    f"{self._object_bodies_by_world.shape[1]}"
                )
        self.restore(poses)

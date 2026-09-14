# Rope scene on NVIDIA Newton, adapted from DINO-WM's env/deformable_env (MIT);
# solver stack, ADMM coupling and IK from Newton's Franka cable examples
# (The Newton Developers, Apache-2.0).
"""Newton simulation of a Franka pushing a rope on a table.

The physics half of the rope env: it owns the Newton model, the solvers, the IK
that drives the arm, and the headless cameras. The :class:`AgentEnv` surface
lives in :mod:`jepa_agent.envs.rope.wrapper` — nothing here knows about episodes,
goals, or observations dicts.

Composition
-----------
- **Rope** — ``rope_segments`` capsule bodies, either as rigid links on hinges off
  a planar root (``mujoco_chain`` / ``xpbd_chain``) or as a Cosserat rod
  (:class:`newton.Rod`, ``add_rod``) with stretch, shear, bend and twist
  stiffness (``vbd_cable``). See :attr:`RopeSceneConfig.rope_model`.
- **Arm** — the stock Franka FR3 (``fr3_franka_hand.urdf``, fetched by
  ``newton.utils.download_asset``), fixed base, solved by
  :class:`newton.solvers.SolverMuJoCo` from PD position targets with full gravity
  compensation.
- **Tool** — a slender capsule welded to the hand body, reaching past the closed
  fingers. The task pushes and never grasps, so the fingers are commanded shut
  and stay out of the contact.
- **Solvers** — ``mujoco_chain`` puts the rope in the arm's own MuJoCo model, so
  there is one solver and no coupling at all. The other two run a second solver
  (XPBD or VBD) and bridge it to the arm with ``SolverCoupledADMM``, which draws
  robot-rope contact from the model's own collision pairs.

Provenance: the solver/IK/coupling arrangement and its tuned constants follow
Newton's Franka cable examples (Apache-2.0, The Newton Developers), whose cable
settings in turn mirror IsaacLab's ``franka_cable_env_cfg``.

Units are SI and the frame is z-up, so the workspace is the Franka's real one.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, cast

import newton
import newton.ik as ik
import newton.utils
import numpy as np
import warp as wp
from newton.sensors import SensorTiledCamera
from newton.solvers import SolverMuJoCo, SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from jepa_agent.envs.rope import state as rope_state_mod
from jepa_agent.envs.rope.config import (
    CONTACT_GAP,
    CONTACT_KD,
    CONTACT_KE,
    CONTACT_MARGIN,
    CONTACT_MU,
    FRANKA_HOME,
    HAND_TO_FINGERTIP,
    RIGID_GAP,
    RopeSceneConfig,
)

ROPE_COLOR = (0.15, 0.35, 0.75)
"""Rope colour; the tool is red so the two never read as one object."""


def _label_index(labels: list[str], suffix: str) -> int:
    for index, label in enumerate(labels):
        if label.endswith(suffix):
            return index
    raise ValueError(f"no label ending in {suffix!r}; have {labels}")


def _look_at(eye: Any, target: Any, up: Any = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera-to-world rotation as an ``(x, y, z, w)`` quaternion.

    Newton's tiled camera uses the OpenGL convention: the camera looks along its
    local -Z with local +Y up, so the rotation's columns are
    ``[right, up, -forward]``.
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, dtype=np.float64)
    if abs(float(np.dot(forward, up))) > 1.0 - 1e-6:
        # Straight down (or up): the usual right-vector cross product degenerates.
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    mat = np.column_stack([right, true_up, -forward])

    trace = mat.trace()
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        quat = np.array(
            [
                (mat[2, 1] - mat[1, 2]) * s,
                (mat[0, 2] - mat[2, 0]) * s,
                (mat[1, 0] - mat[0, 1]) * s,
                0.25 / s,
            ]
        )
    else:
        i = int(np.argmax(np.diag(mat)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + mat[i, i] - mat[j, j] - mat[k, k])
        quat = np.zeros(4)
        quat[3] = (mat[k, j] - mat[j, k]) / s
        quat[i] = 0.25 * s
        quat[j] = (mat[j, i] + mat[i, j]) / s
        quat[k] = (mat[k, i] + mat[i, k]) / s
    return quat / np.linalg.norm(quat)


def tool_down_quat(yaw: float) -> np.ndarray:
    """Tool-pointing-down orientation with the wrist yawed by ``yaw`` [rad].

    ``Rz(yaw) * Rx(pi)``: the hand's local +Z (the tool axis) flips to world -Z.
    A round stick does not care geometrically, but yawing keeps the wrist trailing
    the sweep instead of folding the elbow into the table.
    """
    half = 0.5 * float(yaw)
    # Rz(yaw) = (0, 0, sin, cos); Rx(pi) = (1, 0, 0, 0). Hamilton product of the two.
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float64)


@wp.kernel
def _hold_fingers(joint_q: wp.array2d[float], idx0: int, idx1: int, width: float):
    """Pin the two finger coords after the IK solve: the tool pushes, not the fingers."""
    world = wp.tid()
    # Warp compiles kernel bodies itself; mypy reads them as Python and does not
    # know wp.array2d supports indexed assignment.
    joint_q[world, idx0] = width  # type: ignore[index]
    joint_q[world, idx1] = width  # type: ignore[index]


def _identity_quat() -> Any:
    """Identity rotation as a Warp float32 quaternion.

    Both spellings Warp offers trip over their own stubs while working fine at
    runtime: ``wp.quat_identity()`` is generic and its ``dtype`` type-var rejects
    every concrete float type, and ``wp.quatf`` is declared as taking
    ``wp.float32`` scalars rather than Python floats. Wrapping it once keeps that
    workaround in a single place instead of at each of its call sites.
    """
    return wp.quatf(0.0, 0.0, 0.0, 1.0)  # type: ignore[call-overload]


def _quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate ``vec`` by the ``(x, y, z, w)`` quaternion ``quat``."""
    axis, w = np.asarray(quat[:3], dtype=np.float64), float(quat[3])
    return vec + 2.0 * w * np.cross(axis, vec) + 2.0 * np.cross(axis, np.cross(axis, vec))


class RopeScene:
    """One Newton world: table, Franka with a push tool, and a rope.

    Construction is expensive (asset download on first use, then Warp kernel
    compilation), so build it once per process and drive it with
    :meth:`reset` / :meth:`push`.
    """

    def __init__(self, cfg: RopeSceneConfig | None = None, device: str | None = None) -> None:
        self.cfg = cfg or RopeSceneConfig()
        self._device = device
        #: independent environments in this model; every per-world quantity
        #: (rope state, tool pose, IK target) carries a leading axis of this size
        self.world_count = int(self.cfg.world_count)
        if self.world_count < 1:
            raise ValueError(f"world_count must be >= 1, got {self.world_count}")
        # Declared here rather than inferred: `_emit_world` fills these with the
        # template's indices and `_expand_world_indices` then rewrites them to
        # span every world, which is a cycle mypy cannot resolve on its own.
        self.franka_bodies: list[int]
        self.franka_joints: list[int]
        self.franka_shapes: list[int]
        self.rope_bodies: list[int]
        self.rope_joints: list[int]
        self.rope_shapes: list[int]
        self.gripper_bodies: list[int]
        self.hand_body: int
        self._build_model()
        self._build_solvers()
        self._build_ik()
        self._build_cameras()
        # The build pose, snapshotted once nothing has stepped yet. It has to come
        # *after* a home: eval_fk is what poses the chains from their joint
        # coordinates, while the cable's ROD bodies already carry theirs. reset(None)
        # then restores from this rather than trusting eval_fk, which does not move
        # ROD bodies at all (see reset).
        self._home_arm()
        self._build_poses = self.state_0.body_q.numpy()[self._rope_bodies_by_world].copy()
        # reset() steps the sim, so the graph handle must exist (empty) first;
        # capture then runs against an already-homed scene.
        self._graph: Any = None
        self.reset()
        self._capture_graph()

    # -- construction -----------------------------------------------------------

    def _add_franka(self, builder: Any) -> None:
        """Add the fixed-base FR3 at the table origin, seeded at the home pose."""
        urdf = newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf"
        builder.add_urdf(
            str(urdf),
            xform=wp.transform(wp.vec3(0.0, 0.0, self.cfg.table_height), _identity_quat()),
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
            force_show_colliders=False,
        )
        builder.joint_q[: len(FRANKA_HOME)] = list(FRANKA_HOME)
        builder.joint_target_q[: len(FRANKA_HOME)] = list(FRANKA_HOME)

    def _build_model(self) -> None:
        """One world per environment, all in one Newton model.

        The whole scene is emitted once into a template and replicated: frame cost
        is dominated by kernel *dispatch* rather than by the work inside each
        kernel (measured flat from 4 to 96 rope bodies), so N worlds ride in the
        same launches as one. The ground plane is added once to the outer builder,
        after replication — it is shared, and replicating an infinite plane per
        world would only stack coincident planes. This follows Newton's own
        ``example_franka_cable_ik_pick_place``, which is multi-world by design.
        """
        cfg = self.cfg
        template: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        template.rigid_gap = RIGID_GAP
        SolverMuJoCo.register_custom_attributes(template)
        if cfg.rope_model == "vbd_cable":
            SolverVBD.register_custom_attributes(template)
        self._emit_world(template)

        bodies_per_world = template.body_count
        joints_per_world = template.joint_count
        shapes_per_world = template.shape_count

        builder: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = RIGID_GAP
        builder.replicate(template, world_count=self.world_count)
        self._expand_world_indices(bodies_per_world, joints_per_world, shapes_per_world)

        # Contact material on the gripper side, applied after replication so it
        # reaches every world's copy. Only the hand/finger shapes: the rest of the
        # Franka comes from URDF and has no business in the rope's contact.
        gripper = set(self.gripper_bodies)
        for shape, body in enumerate(builder.shape_body):
            if body in gripper:
                builder.shape_material_ke[shape] = CONTACT_KE
                builder.shape_material_kd[shape] = CONTACT_KD
                builder.shape_material_mu[shape] = CONTACT_MU

        self.ground_shapes = [
            builder.add_ground_plane(
                height=cfg.table_height,
                cfg=newton.ModelBuilder.ShapeConfig(
                    ke=CONTACT_KE,
                    kd=CONTACT_KD,
                    mu=CONTACT_MU,
                    margin=CONTACT_MARGIN,
                    gap=CONTACT_GAP,
                ),
                # Newton's default ground is near-black (0.125, 0.125, 0.15), which
                # renders the rope as a bright line floating in a void. A light,
                # matte tabletop puts the blue rope and the white arm against a
                # plain background.
                color=(0.62, 0.59, 0.54),
                label="table",
            )
        ]

        builder.color()
        self.model: Any = builder.finalize(device=self._device)
        self.device = self.model.device
        self.control: Any = self.model.control()
        self.state_0: Any = self.model.state()
        self.state_1: Any = self.model.state()

    def _expand_world_indices(self, bodies: int, joints: int, shapes: int) -> None:
        """Lift the template's index lists to every replicated world.

        ``replicate`` lays worlds out contiguously, so world ``w``'s copy of
        template entity ``i`` is at ``w * per_world_stride + i``.
        """

        def expand(ids: list[int], stride: int) -> list[int]:
            return [world * stride + i for world in range(self.world_count) for i in ids]

        self.franka_bodies = expand(self.franka_bodies, bodies)
        self.franka_joints = expand(self.franka_joints, joints)
        self.franka_shapes = expand(self.franka_shapes, shapes)
        self.rope_bodies = expand(self.rope_bodies, bodies)
        self.rope_joints = expand(self.rope_joints, joints)
        self.rope_shapes = expand(self.rope_shapes, shapes)
        self.gripper_bodies = expand(self.gripper_bodies, bodies)
        #: (world_count,) the hand body carrying the tool, one per world
        self.hand_bodies = expand([self.hand_body], bodies)
        #: (world_count, rope_segments) rope bodies grouped by world, for the
        #: per-world state views — `expand` emits them world-major
        self._rope_bodies_by_world = np.asarray(self.rope_bodies).reshape(self.world_count, -1)

    def _emit_world(self, builder: Any) -> None:
        """Emit one environment — arm, welded tool, rope — into ``builder``.

        No ground plane and no ``finalize``: this is the template that
        :meth:`_build_model` replicates.
        """
        cfg = self.cfg
        # Newton's public API types many Model/State arrays as optional and
        # resolves several helper namespaces dynamically, so its handles are
        # annotated Any at this boundary — the same convention the ManiSkill
        # wrapper uses for its sim handle.

        # --- arm (added first, so its joint coords line up with the IK model's) ---
        self._add_franka(builder)
        self.franka_bodies = list(range(builder.body_count))
        self.franka_joints = list(range(builder.joint_count))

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
        for body in self.franka_bodies:
            gravcomp.values[body] = 1.0

        # --- push tool, welded to the hand body past the closed fingers ---
        self.hand_body = _label_index(builder.body_label, "fr3_hand")
        half_tool = 0.5 * cfg.tool_length
        builder.add_shape_capsule(
            self.hand_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, HAND_TO_FINGERTIP + half_tool), _identity_quat()),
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
            color=(0.85, 0.25, 0.2),
            label="push_tool",
        )
        self.tool_tip_offset = HAND_TO_FINGERTIP + cfg.tool_length
        self.franka_shapes = list(range(builder.shape_count))

        # Hand and fingers carry the tool; they are what VBD must see.
        self.gripper_bodies = [
            body
            for body in self.franka_bodies
            if "hand" in builder.body_label[body] or "finger" in builder.body_label[body]
        ]
        if not self.gripper_bodies:
            raise RuntimeError("could not locate the Franka hand/finger bodies")

        # --- rope (either model; both yield rope_segments capsule bodies) ---
        rope_body_start = builder.body_count
        rope_joint_start = builder.joint_count
        rope_shape_start = builder.shape_count
        if cfg.rope_model == "vbd_cable":
            self._emit_vbd_cable(builder)
        else:
            # mujoco_chain and xpbd_chain are the same articulated rope; they
            # differ only in which solver advances it.
            self._emit_chain(builder)
        self.rope_bodies = list(range(rope_body_start, builder.body_count))
        self.rope_joints = list(range(rope_joint_start, builder.joint_count))
        self.rope_shapes = list(range(rope_shape_start, builder.shape_count))

    def _rope_shape_cfg(self, density: float) -> Any:
        return newton.ModelBuilder.ShapeConfig(
            density=density,
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=CONTACT_MU,
            margin=CONTACT_MARGIN,
            gap=CONTACT_GAP,
        )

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
            cfg=self._rope_shape_cfg(cfg.cable_density),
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
        shape_cfg = self._rope_shape_cfg(cfg.chain_density)
        dof = newton.ModelBuilder.JointDofConfig

        bodies: list[int] = []
        joints: list[int] = []
        for segment in range(cfg.rope_segments):
            centre = start + direction * ((segment + 0.5) * segment_length)
            # This xform is the intended pose, but it does not set one: an
            # articulated body's pose comes from forward kinematics over the
            # joint coordinates, which the root seeds below.
            body = builder.add_link(
                xform=wp.transform(wp.vec3(*centre.tolist()), _identity_quat()),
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
                            wp.vec3(0.0, 0.0, float(start[2])), _identity_quat()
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
                    parent_xform=wp.transform(wp.vec3(half_segment, 0.0, 0.0), _identity_quat()),
                    child_xform=wp.transform(wp.vec3(-half_segment, 0.0, 0.0), _identity_quat()),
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

    def _rope_solver(self) -> Any:
        """Factory for the solver that advances the rope, chosen by ``rope_model``."""
        cfg = self.cfg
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

    def _build_solvers(self) -> None:
        """One solver for everything (``mujoco_chain``), or two and a coupling.

        ``mujoco_chain`` hands the rope's articulation to the same MuJoCo solver
        that already runs the arm, so there is no second solver and no coupling
        at all. Profiling put almost the entire frame in the ADMM loop, with the
        arm's own MuJoCo solve at 0%, so deleting the loop is the lever.

        ADMM rather than proxy coupling: it resolves robot-rope contact as real
        rigid contact drawn from the model's own collision pairs, so one coupling
        path serves both rope models. Proxy coupling instead exposes the gripper
        to the rope's solver as a virtual body, which only makes sense when that
        solver is a deformable one.
        """
        cfg = self.cfg
        if cfg.rope_model == "mujoco_chain":
            self.solver: Any = self._mujoco_solver(self.model)
            self._prepare_contacts()
            return

        rope_entry = "vbd" if cfg.rope_model == "vbd_cable" else "xpbd"
        self.solver = SolverCoupledADMM(
            model=self.model,
            entries=[
                SolverCoupled.Entry(
                    name="mjc",
                    solver=self._mujoco_solver,
                    bodies=self.franka_bodies,
                    joints=self.franka_joints,
                ),
                SolverCoupled.Entry(
                    name=rope_entry,
                    solver=self._rope_solver(),
                    bodies=self.rope_bodies,
                    joints=self.rope_joints,
                ),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=cfg.admm_iterations,
                rho=cfg.admm_rho,
                gamma=cfg.admm_gamma,
                baumgarte=cfg.admm_baumgarte,
                rigid_contact_matching="latest",
                contact_pairs=[
                    SolverCoupledADMM.ContactPair(source="mjc", destination=rope_entry),
                ],
            ),
        )
        self._prepare_contacts()

    def _mujoco_solver(self, model: Any) -> Any:
        cfg = self.cfg
        # Constraint and contact budgets are per-model, not per-world, so they
        # have to grow with the batch or the extra worlds silently run out of
        # rows. mujoco_chain puts the rope in this model too, so its budget also
        # has to track rope_segments: at 48 segments a fixed 256 overflowed
        # ("Number of Newton contacts exceeded MJWarp limit").
        per_world = 16 if cfg.rope_model != "mujoco_chain" else 32 + 4 * cfg.rope_segments
        return SolverMuJoCo(
            model=model,
            solver="newton",
            integrator="implicitfast",
            iterations=cfg.mujoco_iterations,
            ls_iterations=cfg.mujoco_ls_iterations,
            use_mujoco_contacts=False,
            njmax=max(1024, 4 * per_world * self.world_count),
            nconmax=max(256, per_world * self.world_count),
        )

    def _prepare_contacts(self) -> None:
        """Build the contact pipeline; only a coupled solver pre-binds it."""
        # Unfiltered: contact between the tool and the rope has to reach whichever
        # solver owns the rope, so filtering this to ground contacts would leave
        # the rope untouchable.
        self.collision_pipeline: Any = newton.CollisionPipeline(self.model)
        self.contacts: Any = self.collision_pipeline.contacts()
        if isinstance(self.solver, SolverCoupled):
            # A plain solver takes contacts at step(); only the coupled one has to
            # hand them down to its entries up front.
            self.solver.prepare_contacts(self.contacts)

    def _build_ik(self) -> None:
        """IK runs on a Franka-only model so the solver never sees the rope's bodies."""
        ik_builder: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        self._add_franka(ik_builder)
        self.ik_model: Any = ik_builder.finalize(device=self.device)
        self.n_coords = self.ik_model.joint_coord_count

        # The arm's coords come first within each world, so a (world, coord)
        # view of the batched model's joint_q slices straight to the arm.
        worlds = self.world_count
        self.ik_joint_q: Any = wp.clone(
            self.model.joint_q.reshape((worlds, -1))[:, : self.n_coords]
        )
        self._home_ik_q = self.ik_joint_q.numpy().copy()
        self._control_target_q: Any = self.control.joint_target_q.reshape((worlds, -1))
        self._home_target_q = self._control_target_q.numpy().copy()
        self._finger_idx = (self.n_coords - 2, self.n_coords - 1)

        hand = _label_index(self.ik_model.body_label, "fr3_hand")
        self._ik_target_pos: Any = wp.array(
            [wp.vec3(0.0, 0.0, 0.0)] * worlds, dtype=wp.vec3, device=self.device
        )
        self._ik_target_rot: Any = wp.array(
            [wp.vec4(0.0, 0.0, 0.0, 1.0)] * worlds, dtype=wp.vec4, device=self.device
        )
        objectives: list[Any] = [
            ik.IKObjectivePosition(
                link_index=hand,
                # Command the tool *tip*, so an action's (x, y) is where the tip goes.
                link_offset=wp.vec3(0.0, 0.0, self.tool_tip_offset),
                target_positions=self._ik_target_pos,
            ),
            ik.IKObjectiveRotation(
                link_index=hand,
                link_offset_rotation=_identity_quat(),
                target_rotations=self._ik_target_rot,
            ),
            ik.IKObjectiveJointLimit(
                joint_limit_lower=wp.clone(
                    self.model.joint_limit_lower.reshape((worlds, -1))[:, : self.n_coords]
                ).flatten(),
                joint_limit_upper=wp.clone(
                    self.model.joint_limit_upper.reshape((worlds, -1))[:, : self.n_coords]
                ).flatten(),
                weight=10.0,
            ),
        ]
        self.ik_solver: Any = ik.IKSolver(
            model=self.ik_model,
            n_problems=worlds,
            objectives=objectives,
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

    def _build_cameras(self) -> None:
        cfg = self.cfg
        # cast, not a plain annotation: mypy narrows an ``Any``-declared attribute
        # back to the assigned type inside the scope that assigns it, and Newton
        # resolves SensorTiledCamera.utils / .default_render_config dynamically.
        self._sensor = cast(Any, SensorTiledCamera(model=self.model))
        self._sensor.default_render_config.enable_shadows = True
        self._sensor.default_render_config.enable_textures = True
        self._sensor.utils.create_default_light(enable_shadows=True)

        def camera(size: int, fov: float, eye: Any, target: Any) -> dict[str, Any]:
            return {
                "size": size,
                "rays": self._sensor.utils.compute_camera_rays_pinhole(
                    size, size, camera_fovs=math.radians(fov)
                ),
                # (world_count, camera_count, h, w) — sized from the model itself.
                "image": self._sensor.utils.create_color_image_output(size, size, 1),
                # (camera_count, world_count). Worlds are replicated without
                # spacing, so they share coordinates and every world sees the
                # same camera pose; the raytracer renders each world separately.
                "xform": wp.array(
                    [
                        [wp.transformf(wp.vec3f(*eye), wp.quatf(*_look_at(eye, target).tolist()))]
                        * self.world_count
                    ],
                    dtype=wp.transformf,
                    device=self.device,
                ),
            }

        self._cameras = {
            "obs": camera(cfg.image_size, cfg.camera_fov, cfg.camera_eye, cfg.camera_target),
            "scene": camera(
                cfg.scene_image_size,
                cfg.scene_camera_fov,
                cfg.scene_camera_eye,
                cfg.scene_camera_target,
            ),
        }

    # -- state ------------------------------------------------------------------

    def rope_state(self) -> np.ndarray:
        """Every world's rope state: ``(world_count, rope_segments * 7)``."""
        poses = self.state_0.body_q.numpy()[self._rope_bodies_by_world]
        return np.stack([rope_state_mod.pack(world) for world in poses])

    def tool_tip(self) -> np.ndarray:
        """World position of each world's tool tip [m], ``(world_count, 3)``."""
        poses = self.state_0.body_q.numpy()[self.hand_bodies].astype(np.float64)
        offset = np.array([0.0, 0.0, self.tool_tip_offset])
        return poses[:, :3] + np.stack([_quat_rotate(pose[3:], offset) for pose in poses])

    def tool_orientation(self) -> np.ndarray:
        """Each world's hand (and so tool) orientation, ``(world_count, 4)`` xyzw."""
        return self.state_0.body_q.numpy()[self.hand_bodies][:, 3:].astype(np.float64)

    def reset(self, rope_state: np.ndarray | None = None) -> None:
        """Park every arm at home and put each world's rope at its given state.

        ``rope_state`` is ``(world_count, rope_segments * 7)``, or ``None`` to
        restore every rope to its build pose. The arm is re-homed here, but *not*
        between pushes, so the episode state is the rope alone while the rendered
        frame is not (docs/envs/rope.md).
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
            if poses.shape[1] != self._rope_bodies_by_world.shape[1]:
                raise ValueError(
                    f"rope state has {poses.shape[1]} segments, scene has "
                    f"{self._rope_bodies_by_world.shape[1]}"
                )

        self._home_arm()
        # Always take the body_q path, even for the build pose. _home_arm's eval_fk
        # re-poses the chains from their joint coordinates, but it does NOT touch
        # ROD bodies -- Newton advances those directly in SolverVBD -- and
        # ``flags=0`` below deliberately skips the BODY_Q copy that would. So for
        # vbd_cable a reset(None) used to leave the cable exactly where the last
        # push left it, which then fed a bent rope to sample_random_start_state as
        # if it were the straight build pose.
        if poses is None:
            poses = self._build_poses
        body_q = self.state_0.body_q.numpy().copy()
        body_q[self._rope_bodies_by_world] = poses
        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.zero_()
        # Joint coords are the solvers' currency; resync them from the poses.
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)

        # A restore teleports both the arm (from wherever the last push left it)
        # and the rope. VBD is position-based and caches ``body_q_prev``, contact
        # multipliers and a coupling snapshot from the previous step, so without
        # clearing them the teleport reads as motion over one dt: measured 1.2 m
        # of rope launch on the very next frame, diverging to metres within ten.
        #
        # ``flags=0`` is load-bearing. The default (``flags=None``) resets every
        # state quantity, and BODY_Q resets mean "copy ``model.body_q``" — the
        # build pose — not "restore what was just authored", so a default reset
        # silently discards the poses written above and every episode starts from
        # the straight build rope. With ``flags=0`` the solver clears its history
        # only and rebaselines from the pose it is given at the next step.
        self.solver.reset(self.state_0, flags=0)
        # The pose moved discontinuously, so frame-to-frame contact correspondence
        # from before the restore is meaningless; the pipeline owns that history.
        self.collision_pipeline.reset_contact_matching()

    def _home_arm(self) -> None:
        """Put both state buffers at the model's build pose and park IK there."""
        for state in (self.state_0, self.state_1):
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
        self.state_0.body_qd.zero_()
        self.state_1.body_qd.zero_()
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)
        self.ik_joint_q.assign(self._home_ik_q)
        self._control_target_q.assign(self._home_target_q)
        self._tip = self.tool_tip()
        # Seed the IK target with the pose the arm is already in. Without this it
        # keeps whatever the last push left (or the origin, right after
        # construction) and the arm lunges away from home on the next frame.
        self._set_target(self._tip, self.tool_orientation())

    # -- simulation -------------------------------------------------------------

    def _simulate(self) -> None:
        """One rendered frame: solve IK for the current target, then run the substeps.

        Everything here is device work with a static launch sequence, so it is
        safe to capture into a CUDA graph. The only per-frame input, the IK
        target, is written by :meth:`_set_target` into arrays this reads.
        """
        cfg = self.cfg
        self.ik_solver.step(self.ik_joint_q, self.ik_joint_q, iterations=cfg.ik_iterations)
        wp.launch(
            _hold_fingers,
            dim=self.world_count,
            inputs=[self.ik_joint_q, self._finger_idx[0], self._finger_idx[1], 0.0],
            device=self.device,
        )
        wp.copy(dest=self._control_target_q[:, : self.n_coords], src=self.ik_joint_q)

        dt = cfg.frame_dt / cfg.substeps
        for _ in range(cfg.substeps):
            self.state_0.clear_forces()
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
            newton.eval_ik(self.model, self.state_1, self.state_1.joint_q, self.state_1.joint_qd)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _capture_graph(self) -> None:
        """Try to capture one frame; an even substep count keeps the state
        double-buffer swap consistent across graph replays."""
        self._graph = None
        if not (self.cfg.use_cuda_graph and self.device.is_cuda):
            return
        if self.cfg.substeps % 2:
            raise ValueError(
                f"substeps must be even for CUDA graph capture, got {self.cfg.substeps}: "
                "an odd count leaves state_0/state_1 swapped after each replay"
            )
        try:
            with wp.ScopedDevice(self.device), wp.ScopedCapture() as capture:
                self._simulate()
            self._graph = capture.graph
        except Exception:  # capture is an optimization, never a hard requirement
            self._graph = None

    def _step_frame(self) -> None:
        if self._graph is not None:
            with wp.ScopedDevice(self.device):
                wp.capture_launch(self._graph)
        else:
            self._simulate()

    def _set_target(self, position: np.ndarray, orientation: np.ndarray) -> None:
        """Write every world's IK target; ``(world_count, 3)`` and ``(world_count, 4)``."""
        worlds = self.world_count
        self._ik_target_pos.assign(np.asarray(position, dtype=np.float32).reshape(worlds, 3))
        self._ik_target_rot.assign(np.asarray(orientation, dtype=np.float32).reshape(worlds, 4))

    def settle(self, frames: int, on_frame: Any = None) -> None:
        """Advance ``frames`` with the arm holding its current IK target.

        Used after a state restore, so the rope resolves contact with the table
        before anything observes or scores it.
        """
        for _ in range(int(frames)):
            self._step_frame()
            if on_frame is not None:
                on_frame()

    def _push_targets(self, action: np.ndarray, tip: np.ndarray, cloud: np.ndarray) -> np.ndarray:
        """One world's per-frame tool-tip targets for a push, ``(frames, 3)``.

        The push is travel to above the start, descend, sweep to the end, lift.
        Step length comes from the tool's distance to the rope: contact physics
        only cares about tool speed where there IS contact, and everywhere else
        the frames go on moving an arm through empty air at 4 mm a frame. The
        sweep is therefore resolved exactly as it would be at ``eef_speed``
        throughout, and the travel, descent and lift need not be.

        ``cloud`` is the rope now. It is exact until the tool first touches the
        rope, and afterwards the tool pushes the rope *ahead* of itself, so these
        stale positions sit at or behind the tool and the gate only ever errs
        towards the slow speed.
        """
        cfg = self.cfg
        start_xy, end_xy = action[:2], action[2:]
        hover_z = cfg.table_height + cfg.hover_height
        push_z = cfg.table_height + cfg.push_height
        waypoints = [
            tip,
            np.array([start_xy[0], start_xy[1], hover_z]),
            np.array([start_xy[0], start_xy[1], push_z]),
            np.array([end_xy[0], end_xy[1], push_z]),
            np.array([end_xy[0], end_xy[1], hover_z]),
        ]

        near_step = max(cfg.eef_speed * cfg.frame_dt, 1e-6)
        far_step = max(cfg.travel_speed * cfg.frame_dt, near_step)
        targets: list[np.ndarray] = []
        for begin, finish in itertools.pairwise(waypoints):
            span = finish - begin
            length = float(np.linalg.norm(span))
            if length < 1e-9:
                continue
            direction = span / length
            travelled = 0.0
            while travelled < length - 1e-12:
                gap = float(np.linalg.norm(cloud - (begin + direction * travelled), axis=1).min())
                travelled = min(
                    travelled + (near_step if gap <= cfg.contact_gate else far_step), length
                )
                targets.append(begin + direction * travelled)
        return np.stack(targets) if targets else np.stack([waypoints[-1]])

    def push(self, actions: np.ndarray, on_frame: Any = None) -> None:
        """Execute one planar push primitive per world.

        ``actions`` is ``(world_count, 4)`` — ``[x_start, y_start, x_end, y_end]``
        in metres. Every world's path is expanded to per-frame tool-tip targets
        up front and the batch is stepped together; worlds whose own push needs
        fewer frames hold their final target while the longest one finishes, so
        the arm simply waits with the rope untouched. ``on_frame`` is called once
        per simulated frame (the video script); the env passes nothing and only
        observes the final state.
        """
        cfg = self.cfg
        actions = np.asarray(actions, dtype=np.float64).reshape(self.world_count, 4)

        # Yaw each wrist along its own push, so the arm trails the sweep.
        deltas = actions[:, 2:] - actions[:, :2]
        orientation = np.stack(
            [
                tool_down_quat(math.atan2(d[1], d[0]) if float(np.linalg.norm(d)) > 1e-9 else 0.0)
                for d in deltas
            ]
        )

        clouds = [rope_state_mod.positions(state) for state in self.rope_state()]
        paths = [
            self._push_targets(action, tip, cloud)
            for action, tip, cloud in zip(actions, self._tip, clouds, strict=True)
        ]
        frames = max(len(path) for path in paths)
        # Pad by repeating each world's last target: a world that is done holds
        # its retracted pose, which is exactly what the settle below does anyway.
        targets = np.stack(
            [np.concatenate([p, np.repeat(p[-1:], frames - len(p), axis=0)]) for p in paths]
        )

        for frame in range(frames):
            self._set_target(targets[:, frame], orientation)
            self._step_frame()
            if on_frame is not None:
                on_frame()

        # Hold the retracted pose so the rope stops ringing before it is observed.
        for _ in range(cfg.settle_frames):
            self._step_frame()
            if on_frame is not None:
                on_frame()
        self._tip = targets[:, -1]

    # -- rendering --------------------------------------------------------------

    def render(self, view: str = "obs") -> np.ndarray:
        """Raytrace every world from the named camera: ``(world_count, size, size, 3)`` uint8 RGB.

        Headless by construction: :class:`newton.sensors.SensorTiledCamera` is a
        Warp raytracer, so this needs no OpenGL/EGL/X11 context and runs over SSH
        and on cluster nodes.
        """
        if view not in self._cameras:
            raise ValueError(f"unknown camera {view!r}; have {sorted(self._cameras)}")
        camera = self._cameras[view]
        self.model.bvh_refit_shapes(self.state_0)
        self.model.bvh_refit_particles(self.state_0)
        self._sensor.update(
            self.state_0,
            camera["xform"],
            camera["rays"],
            color_image=camera["image"],
            clear_data=SensorTiledCamera.GRAY_CLEAR_DATA,
        )
        size = camera["size"]
        packed = camera["image"].numpy().reshape(self.world_count, size, size)
        return packed.view(np.uint8).reshape(self.world_count, size, size, 4)[..., :3].copy()

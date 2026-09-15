# Solver stack, ADMM coupling, IK and camera arrangement from Newton's Franka
# cable examples (Apache-2.0, The Newton Developers).
"""A Franka on a table in Newton: model, solvers, IK, cameras, the push primitive.

Everything here is engine and arm plumbing, shared by every task in this package.
A task subclasses :class:`NewtonScene` and adds exactly one thing — the object
being manipulated — through four hooks:

``_register_object_attributes``
    Register the object solver's custom model attributes, before emission.
``_emit_object``
    Emit the object into the per-world template.
``_object_solver``
    ``None`` if the object rides the arm's own MuJoCo solver, else a factory for
    the second solver that ADMM will couple to the arm.
``_mujoco_budget_per_world``
    Constraint/contact rows the object needs when it does ride MuJoCo.

The base then owns the model, the replication into worlds, the solvers, the IK
that drives the arm, the headless cameras, state restore, and the push primitive.
No :class:`AgentEnv` surface: nothing here knows about episodes, goals or
observation dicts.

Units are SI and the frame is z-up, so the workspace is the Franka's real one.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, cast

import newton
import newton.ik as ik
import numpy as np
import warp as wp
from newton.sensors import SensorTiledCamera
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from jepa_agent.envs.newton.config import (
    CONTACT_GAP,
    CONTACT_KD,
    CONTACT_KE,
    CONTACT_MARGIN,
    CONTACT_MU,
    RIGID_GAP,
    NewtonSceneConfig,
)
from jepa_agent.envs.newton.franka import (
    add_franka,
    emit_arm,
    identity_quat,
    label_index,
    quat_rotate,
    tool_down_quat,
)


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


@wp.kernel
def _hold_fingers(joint_q: wp.array2d[float], idx0: int, idx1: int, width: float):
    """Pin the two finger coords after the IK solve: the tool pushes, not the fingers."""
    world = wp.tid()
    # Warp compiles kernel bodies itself; mypy reads them as Python and does not
    # know wp.array2d supports indexed assignment.
    joint_q[world, idx0] = width  # type: ignore[index]
    joint_q[world, idx1] = width  # type: ignore[index]


class NewtonScene:
    """One Newton model: table, Franka with a push tool, and one manipulated object.

    Construction is expensive (asset download on first use, then Warp kernel
    compilation), so build it once per process and drive it with :meth:`reset` /
    :meth:`push`.
    """

    def __init__(self, cfg: NewtonSceneConfig, device: str | None = None) -> None:
        self.cfg = cfg
        self._device = device
        #: independent environments in this model; every per-world quantity
        #: (object state, tool pose, IK target) carries a leading axis of this size
        self.world_count = int(cfg.world_count)
        if self.world_count < 1:
            raise ValueError(f"world_count must be >= 1, got {self.world_count}")
        # Declared here rather than inferred: `_emit_world` fills these with the
        # template's indices and `_expand_world_indices` then rewrites them to
        # span every world, which is a cycle mypy cannot resolve on its own.
        self.franka_bodies: list[int]
        self.franka_joints: list[int]
        self.franka_shapes: list[int]
        self.object_bodies: list[int]
        self.object_joints: list[int]
        self.object_shapes: list[int]
        self.gripper_bodies: list[int]
        self.hand_body: int
        self._build_model()
        self._build_solvers()
        self._build_ik()
        self._build_cameras()
        # The build pose, snapshotted once nothing has stepped yet. It has to come
        # *after* a home: eval_fk is what poses articulated bodies from their joint
        # coordinates, while a rod's bodies already carry theirs. restore(None)
        # then restores from this rather than trusting eval_fk, which does not move
        # ROD bodies at all (see restore).
        self._home_arm()
        #: the tool pose every push returns to, so the arm is never part of what
        #: distinguishes one observation from another (see :meth:`push`)
        self._home_tip = self._tip.copy()
        self._home_quat = self.tool_orientation()
        self._build_poses = self.state_0.body_q.numpy()[self._object_bodies_by_world].copy()
        # restore() steps the sim, so the graph handle must exist (empty) first;
        # capture then runs against an already-homed scene.
        self._graph: Any = None
        self.restore()
        self._capture_graph()

    # -- object hooks -----------------------------------------------------------

    def _register_object_attributes(self, builder: Any) -> None:
        """Register the object solver's custom model attributes. Default: none."""

    def _emit_object(self, builder: Any) -> None:
        """Emit the manipulated object into the per-world template."""
        raise NotImplementedError

    def _object_solver(self) -> Any:
        """Factory for the object's own solver, or ``None`` to ride the arm's.

        Returning ``None`` is the fast path: the object's articulation goes into
        the same MuJoCo model as the arm, so there is one solver and no coupling.
        """
        return None

    def _mujoco_budget_per_world(self) -> int:
        """Constraint/contact rows one world needs from the arm's MuJoCo solver.

        Budgets are per-*model*, not per-world, so they have to grow with the
        batch — and with the object, when it rides this solver.
        """
        return 16

    # -- construction -----------------------------------------------------------

    def _build_model(self) -> None:
        """One world per environment, all in one Newton model.

        The whole scene is emitted once into a template and replicated: frame cost
        is dominated by kernel *dispatch* rather than by the work inside each
        kernel (measured flat from 4 to 96 object bodies), so N worlds ride in the
        same launches as one. The ground plane is added once to the outer builder,
        after replication — it is shared, and replicating an infinite plane per
        world would only stack coincident planes. This follows Newton's own
        ``example_franka_cable_ik_pick_place``, which is multi-world by design.
        """
        cfg = self.cfg
        template: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        template.rigid_gap = RIGID_GAP
        SolverMuJoCo.register_custom_attributes(template)
        self._register_object_attributes(template)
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
        # Franka comes from URDF and has no business in the object's contact.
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
                # renders the object as a bright shape floating in a void. A light,
                # matte tabletop puts it and the white arm against a plain
                # background.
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
        self.object_bodies = expand(self.object_bodies, bodies)
        self.object_joints = expand(self.object_joints, joints)
        self.object_shapes = expand(self.object_shapes, shapes)
        self.gripper_bodies = expand(self.gripper_bodies, bodies)
        #: (world_count,) the hand body carrying the tool, one per world
        self.hand_bodies = expand([self.hand_body], bodies)
        #: (world_count, object_bodies) object bodies grouped by world, for the
        #: per-world state views — `expand` emits them world-major
        self._object_bodies_by_world = np.asarray(self.object_bodies).reshape(self.world_count, -1)

    def _emit_world(self, builder: Any) -> None:
        """Emit one environment — arm, welded tool, object — into ``builder``.

        No ground plane and no ``finalize``: this is the template that
        :meth:`_build_model` replicates.
        """
        # Newton's public API types many Model/State arrays as optional and
        # resolves several helper namespaces dynamically, so its handles are
        # annotated Any at this boundary — the same convention the ManiSkill
        # wrapper uses for its sim handle.
        arm = emit_arm(builder, self.cfg)
        self.franka_bodies = arm.bodies
        self.franka_joints = arm.joints
        self.franka_shapes = arm.shapes
        self.hand_body = arm.hand_body
        self.gripper_bodies = arm.gripper_bodies
        self.tool_tip_offset = arm.tool_tip_offset

        body_start = builder.body_count
        joint_start = builder.joint_count
        shape_start = builder.shape_count
        self._emit_object(builder)
        self.object_bodies = list(range(body_start, builder.body_count))
        self.object_joints = list(range(joint_start, builder.joint_count))
        self.object_shapes = list(range(shape_start, builder.shape_count))
        if not self.object_bodies:
            raise RuntimeError(f"{type(self).__name__}._emit_object added no bodies")

    def object_shape_cfg(self, density: float) -> Any:
        """Shape config for the manipulated object: the shared contact material."""
        return newton.ModelBuilder.ShapeConfig(
            density=density,
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=CONTACT_MU,
            margin=CONTACT_MARGIN,
            gap=CONTACT_GAP,
        )

    def _build_solvers(self) -> None:
        """One solver for everything, or two and an ADMM coupling.

        When :meth:`_object_solver` returns ``None`` the object's articulation is
        already in the same MuJoCo model as the arm, so there is no second solver
        and no coupling at all. Profiling put almost the entire frame in the ADMM
        loop, with the arm's own MuJoCo solve at 0%, so deleting the loop is the
        lever.

        ADMM rather than proxy coupling: it resolves robot-object contact as real
        rigid contact drawn from the model's own collision pairs, so one coupling
        path serves every object model. Proxy coupling instead exposes the gripper
        to the object's solver as a virtual body, which only makes sense when that
        solver is a deformable one.
        """
        cfg = self.cfg
        object_solver = self._object_solver()
        if object_solver is None:
            self.solver: Any = self._mujoco_solver(self.model)
            self._prepare_contacts()
            return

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
                    name="object",
                    solver=object_solver,
                    bodies=self.object_bodies,
                    joints=self.object_joints,
                ),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=cfg.admm_iterations,
                rho=cfg.admm_rho,
                gamma=cfg.admm_gamma,
                baumgarte=cfg.admm_baumgarte,
                rigid_contact_matching="latest",
                contact_pairs=[
                    SolverCoupledADMM.ContactPair(source="mjc", destination="object"),
                ],
            ),
        )
        self._prepare_contacts()

    def _mujoco_solver(self, model: Any) -> Any:
        cfg = self.cfg
        per_world = self._mujoco_budget_per_world()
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
        # Unfiltered: contact between the tool and the object has to reach whichever
        # solver owns the object, so filtering this to ground contacts would leave
        # the object untouchable.
        self.collision_pipeline: Any = newton.CollisionPipeline(self.model)
        self.contacts: Any = self.collision_pipeline.contacts()
        if isinstance(self.solver, SolverCoupled):
            # A plain solver takes contacts at step(); only the coupled one has to
            # hand them down to its entries up front.
            self.solver.prepare_contacts(self.contacts)

    def _build_ik(self) -> None:
        """IK runs on a Franka-only model so the solver never sees the object's bodies."""
        ik_builder: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        add_franka(ik_builder, self.cfg.table_height)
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

        hand = label_index(self.ik_model.body_label, "fr3_hand")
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
                link_offset_rotation=identity_quat(),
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

    def object_poses(self) -> np.ndarray:
        """Every world's object body poses: ``(world_count, bodies, 7)``."""
        return self.state_0.body_q.numpy()[self._object_bodies_by_world]

    def object_cloud(self) -> np.ndarray:
        """Object body origins, ``(world_count, bodies, 3)``: what gates tool speed."""
        return self.object_poses()[..., :3].astype(np.float64)

    def tool_tip(self) -> np.ndarray:
        """World position of each world's tool tip [m], ``(world_count, 3)``."""
        poses = self.state_0.body_q.numpy()[self.hand_bodies].astype(np.float64)
        offset = np.array([0.0, 0.0, self.tool_tip_offset])
        return poses[:, :3] + np.stack([quat_rotate(pose[3:], offset) for pose in poses])

    def tool_orientation(self) -> np.ndarray:
        """Each world's hand (and so tool) orientation, ``(world_count, 4)`` xyzw."""
        return self.state_0.body_q.numpy()[self.hand_bodies][:, 3:].astype(np.float64)

    def restore(self, poses: np.ndarray | None = None) -> None:
        """Park every arm at home and put each world's object at the given poses.

        ``poses`` is ``(world_count, bodies, 7)``, or ``None`` for the build pose.
        The arm is homed here and again at the end of every push, so the rendered
        frame is a function of the object's state alone.
        """
        if poses is not None:
            poses = np.asarray(poses)
            if poses.shape != self._build_poses.shape:
                raise ValueError(
                    f"object poses have shape {poses.shape}, scene wants {self._build_poses.shape}"
                )

        self._home_arm()
        # Always take the body_q path, even for the build pose. _home_arm's eval_fk
        # re-poses articulated bodies from their joint coordinates, but it does NOT
        # touch ROD bodies -- Newton advances those directly in SolverVBD -- and
        # ``flags=0`` below deliberately skips the BODY_Q copy that would. So for a
        # rod object a restore(None) used to leave it exactly where the last push
        # left it, which then fed a deformed object to start-state sampling as if
        # it were the build pose.
        if poses is None:
            poses = self._build_poses
        body_q = self.state_0.body_q.numpy().copy()
        body_q[self._object_bodies_by_world] = poses
        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.zero_()
        # Joint coords are the solvers' currency; resync them from the poses.
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)

        # A restore teleports both the arm (from wherever the last push left it)
        # and the object. VBD is position-based and caches ``body_q_prev``, contact
        # multipliers and a coupling snapshot from the previous step, so without
        # clearing them the teleport reads as motion over one dt: measured 1.2 m
        # of rope launch on the very next frame, diverging to metres within ten.
        #
        # ``flags=0`` is load-bearing. The default (``flags=None``) resets every
        # state quantity, and BODY_Q resets mean "copy ``model.body_q``" — the
        # build pose — not "restore what was just authored", so a default reset
        # silently discards the poses written above and every episode starts from
        # the build pose. With ``flags=0`` the solver clears its history only and
        # rebaselines from the pose it is given at the next step.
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

        Used after a state restore, so the object resolves contact with the table
        before anything observes or scores it.
        """
        for _ in range(int(frames)):
            self._step_frame()
            if on_frame is not None:
                on_frame()

    def _trace(self, waypoints: list[np.ndarray], cloud: np.ndarray) -> list[np.ndarray]:
        """Per-frame tool-tip targets along a polyline, at the object-gated speed.

        Step length comes from the tool's distance to the object: contact physics
        only cares about tool speed where there IS contact, and everywhere else
        the frames go on moving an arm through empty air at 4 mm a frame. The
        sweep is therefore resolved exactly as it would be at ``eef_speed``
        throughout, and the travel, descent, lift and return home need not be.

        ``cloud`` is the object now. It is exact until the tool first touches it,
        and afterwards the tool pushes the object *ahead* of itself, so these
        stale positions sit at or behind the tool and the gate only ever errs
        towards the slow speed.
        """
        cfg = self.cfg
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
        return targets

    def _push_targets(
        self, action: np.ndarray, tip: np.ndarray, home: np.ndarray, cloud: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """One world's per-frame tool-tip targets, ``((frames, 3), push_frames)``.

        The push is travel to above the start, descend, sweep to the end, lift —
        then return to ``home``. ``push_frames`` is where the return begins, which
        is where the wrist stops trailing the sweep and goes back to its home
        orientation.
        """
        cfg = self.cfg
        start_xy, end_xy = action[:2], action[2:]
        hover_z = cfg.table_height + cfg.hover_height
        push_z = cfg.table_height + cfg.push_height
        retracted = np.array([end_xy[0], end_xy[1], hover_z])
        targets = self._trace(
            [
                tip,
                np.array([start_xy[0], start_xy[1], hover_z]),
                np.array([start_xy[0], start_xy[1], push_z]),
                np.array([end_xy[0], end_xy[1], push_z]),
                retracted,
            ],
            cloud,
        )
        if not targets:
            targets = [retracted]
        push_frames = len(targets)
        targets += self._trace([retracted, home], cloud)
        return np.stack(targets), push_frames

    def push(self, actions: np.ndarray, on_frame: Any = None) -> None:
        """Execute one planar push primitive per world.

        ``actions`` is ``(world_count, 4)`` — ``[x_start, y_start, x_end, y_end]``
        in metres. Every world's path is expanded to per-frame tool-tip targets
        up front and the batch is stepped together; worlds whose own push needs
        fewer frames hold their final target while the longest one finishes, so
        the arm simply waits with the object untouched. ``on_frame`` is called
        once per simulated frame (the video script); the env passes nothing and
        only observes the final state.

        The push ends by driving the tool back to its home pose and settling
        there, so every observation is taken with the arm in the same place. The
        action is a push primitive and the arm is its mechanism, not part of the
        episode state — without the return the rendered frame would encode the
        previous action as well as the object (docs/envs/rope.md, "Re-homing").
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

        paths, pushed = zip(
            *[
                self._push_targets(action, tip, home, cloud)
                for action, tip, home, cloud in zip(
                    actions, self._tip, self._home_tip, self.object_cloud(), strict=True
                )
            ],
            strict=True,
        )
        frames = max(len(path) for path in paths)
        # Pad by repeating each world's last target: a world that is done holds
        # its home pose, which is exactly what the settle below does anyway.
        targets = np.stack(
            [np.concatenate([p, np.repeat(p[-1:], frames - len(p), axis=0)]) for p in paths]
        )
        # The wrist trails the sweep until the retract, then goes back to its home
        # yaw for the return. The jump is in the IK *target*, not the joints: the
        # solver takes a bounded number of iterations per frame, so the wrist turns
        # over the return leg rather than snapping.
        quats = np.stack(
            [
                np.concatenate(
                    [np.repeat(push[None], n, axis=0), np.repeat(rest[None], frames - n, axis=0)]
                )
                for push, rest, n in zip(orientation, self._home_quat, pushed, strict=True)
            ]
        )

        for frame in range(frames):
            self._set_target(targets[:, frame], quats[:, frame])
            self._step_frame()
            if on_frame is not None:
                on_frame()

        # Hold at home so the object stops ringing before it is observed.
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

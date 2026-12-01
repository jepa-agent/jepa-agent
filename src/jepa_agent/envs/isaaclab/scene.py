# FR3 geometry and push primitive adapted from Newton's Franka examples (Apache-2.0).
"""Isaac Lab kit-less scene, with native Newton geometry and batched push control."""

from __future__ import annotations

import itertools
import math
from typing import Any

import newton
import newton.ik as ik
import numpy as np
import warp as wp
from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils.warp import ProxyArray
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonBuilderCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from newton.solvers import SolverMuJoCo

from jepa_agent.envs.isaaclab.config import (
    CONTACT_GAP,
    CONTACT_KD,
    CONTACT_KE,
    CONTACT_MARGIN,
    CONTACT_MU,
    RIGID_GAP,
    IsaacLabSceneConfig,
)
from jepa_agent.envs.isaaclab.franka import (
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


class IsaacLabScene:
    """One Newton model: table, Franka with a push tool, and one manipulated object.

    Construction is expensive (asset download on first use, then Warp kernel
    compilation), so build it once per process and drive it with :meth:`reset` /
    :meth:`push`.
    """

    def __init__(self, cfg: IsaacLabSceneConfig, device: str | None = None) -> None:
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
        if SimulationContext.instance() is not None:
            raise RuntimeError(
                "Isaac Lab permits one live scene per process; close it before creating another"
            )
        self._renderer: Any = None
        self._cameras: dict[str, Any] = {}
        try:
            self._build_model()
            self._build_ik()
            self._home_arm()
            self._home_tip = self._tip.copy()
            self._home_quat = self.tool_orientation()
            self._build_poses = self.state_0.body_q.numpy()[self._object_bodies_by_world].copy()
            self.restore()
            # Capture IK together with the solver substeps, avoiding per-frame Python launches.
            self.manager.activate_newton_actuator_path()
            self.manager.register_post_actuator_callback(self._solve_ik)
        except BaseException:
            self.close()
            raise

    # -- object hooks -----------------------------------------------------------

    def _emit_object(self, builder: Any) -> None:
        raise NotImplementedError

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
        same launches as one. The static table and floor are shared, added once
        after replication so worlds do not stack coincident surfaces. This follows Newton's own
        ``example_franka_cable_ik_pick_place``, which is multi-world by design.
        """
        cfg = self.cfg
        template: Any = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        template.rigid_gap = RIGID_GAP
        SolverMuJoCo.register_custom_attributes(template)
        self._emit_world(template)

        bodies_per_world = template.body_count
        joints_per_world = template.joint_count
        shapes_per_world = template.shape_count

        per_world = self._mujoco_budget_per_world()
        physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                iterations=cfg.mujoco_iterations,
                ls_iterations=cfg.mujoco_ls_iterations,
                use_mujoco_contacts=False,
                njmax=max(1024, 4 * per_world * self.world_count),
                nconmax=max(256, per_world * self.world_count),
            ),
            num_substeps=cfg.substeps,
            collision_decimation=1,
            use_cuda_graph=cfg.use_cuda_graph,
        )
        self.sim = SimulationContext(
            SimulationCfg(
                dt=cfg.frame_dt,
                device=self._device or "cuda:0",
                physics=physics,
                create_stage_in_memory=True,
            )
        )
        self.manager = self.sim.physics_manager
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=self.sim.cfg.physics))
        builder.rigid_gap = RIGID_GAP
        builder.replicate(
            template,
            world_count=self.world_count,
            label_prefixes=[f"/World/envs/env_{i}/" for i in range(self.world_count)],
        )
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

        self.ground_shapes = self._emit_table(builder)

        builder.color()
        self.sim.reset()
        self.model: Any = self.manager.get_model()
        self.device = self.model.device
        self.control: Any = self.manager.get_control()

    def _emit_table(self, builder: Any) -> list[int]:
        """A finite tabletop, four legs and arm pedestal above a lower floor."""
        cfg = self.cfg
        material = newton.ModelBuilder.ShapeConfig(
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=CONTACT_MU,
            margin=CONTACT_MARGIN,
            gap=CONTACT_GAP,
        )
        x, y = cfg.table_center
        hx, hy = (0.5 * side for side in cfg.table_size)
        floor = cfg.table_height - cfg.table_floor_depth

        def box(label, centre, half_size, color):
            return builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(*centre), identity_quat()),
                hx=half_size[0],
                hy=half_size[1],
                hz=half_size[2],
                cfg=material,
                color=color,
                label=label,
            )

        shapes = [
            box(
                "table",
                (x, y, cfg.table_height - 0.5 * cfg.table_thickness),
                (hx, hy, 0.5 * cfg.table_thickness),
                (0.62, 0.59, 0.54),
            )
        ]
        leg_half = 0.5 * (cfg.table_floor_depth - cfg.table_thickness)
        for index, (sx, sy) in enumerate(itertools.product((-1, 1), repeat=2)):
            shapes.append(
                box(
                    f"table_leg_{index}",
                    (x + sx * (hx - 0.035), y + sy * (hy - 0.035), floor + leg_half),
                    (0.02, 0.02, leg_half),
                    (0.16, 0.20, 0.25),
                )
            )
        shapes.append(
            box(
                "robot_pedestal",
                (0.0, 0.0, 0.5 * (floor + cfg.table_height)),
                (0.12, 0.14, 0.5 * cfg.table_floor_depth),
                (0.22, 0.27, 0.32),
            )
        )
        shapes.append(
            builder.add_ground_plane(
                height=floor,
                cfg=material,
                color=(0.24, 0.28, 0.34),
                label="floor",
            )
        )
        return shapes

    @property
    def state_0(self) -> Any:
        return self.manager.get_state_0()

    @property
    def state_1(self) -> Any:
        return self.manager.get_state_1()

    def close(self) -> None:
        sim = getattr(self, "sim", None)
        if sim is not None and SimulationContext.instance() is sim:
            if getattr(self, "_renderer", None) is not None:
                for camera in self._cameras.values():
                    self._renderer.cleanup(camera["data"])
                self._cameras.clear()
            SimulationContext.clear_instance()
            self.sim = None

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

    def _camera(self, view: str) -> dict[str, Any]:
        if view not in ("obs", "scene"):
            raise ValueError(f"unknown camera {view!r}; expected obs or scene")
        if view in self._cameras:
            return self._cameras[view]
        if self._renderer is None:
            self._renderer = self.sim.get_or_create_backend(
                NewtonWarpRendererCfg(
                    enable_shadows=self.cfg.enable_shadows,
                    create_default_light=False,
                    use_cuda_graph=self.cfg.use_cuda_graph,
                )
            )
        cfg = self.cfg
        if view == "obs":
            size, fov, eye, target = (
                cfg.image_size,
                cfg.camera_fov,
                cfg.camera_eye,
                cfg.camera_target,
            )
        else:
            assert cfg.scene_camera_eye is not None
            assert cfg.scene_camera_target is not None
            assert cfg.scene_camera_fov is not None
            size, fov, eye, target = (
                cfg.scene_image_size,
                cfg.scene_camera_fov,
                cfg.scene_camera_eye,
                cfg.scene_camera_target,
            )
        camera_cfg = CameraCfg(
            prim_path=f"/World/{view}", spawn=None, width=size, height=size, data_types=["rgba"]
        )
        spec = CameraRenderSpec(
            camera_cfg, str(self.device), self.world_count, (), self.world_count
        )
        data = self._renderer.create_render_data(spec)
        if not self._cameras:
            direction = np.asarray(cfg.light_direction, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            self._renderer.newton_sensor.utils.create_default_light(
                enable_shadows=cfg.enable_shadows, direction=wp.vec3(*direction.tolist())
            )
        image = ProxyArray(
            wp.zeros((self.world_count, size, size, 4), dtype=wp.uint8, device=self.device)
        )
        self._renderer.set_outputs(data, {"rgba": image})
        # Lab camera orientations use world axes (+X forward, +Z up); convert OpenGL pose.
        quat = wp.quat(*_look_at(eye, target).tolist())
        quat = quat * wp.quat_inverse(wp.quat(0.5, -0.5, -0.5, 0.5))
        positions = ProxyArray(
            wp.array([eye] * self.world_count, dtype=wp.vec3, device=self.device)
        )
        orientations = ProxyArray(
            wp.array([quat] * self.world_count, dtype=wp.quat, device=self.device)
        )
        focal = 0.5 * size / math.tan(0.5 * math.radians(fov))
        intrinsic = np.array(
            [[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        intrinsics = ProxyArray(
            wp.array(
                np.tile(intrinsic, (self.world_count, 1, 1)), dtype=wp.mat33, device=self.device
            )
        )
        self._renderer.update_camera(data, positions, orientations, intrinsics)
        camera = {"data": data, "image": image}
        self._cameras[view] = camera
        return camera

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
        # Restore authored body poses, then recover joint coordinates for the solver.
        if poses is None:
            poses = self._build_poses
        body_q = self.state_0.body_q.numpy().copy()
        body_q[self._object_bodies_by_world] = poses
        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.zero_()
        # Joint coords are the solvers' currency; resync them from the poses.
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)

        self.manager.invalidate_body_state()
        self.manager.forward()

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

    def _solve_ik(self) -> None:
        self.ik_solver.step(self.ik_joint_q, self.ik_joint_q, iterations=self.cfg.ik_iterations)
        wp.launch(
            _hold_fingers,
            dim=self.world_count,
            inputs=[self.ik_joint_q, self._finger_idx[0], self._finger_idx[1], 0.0],
            device=self.device,
        )
        wp.copy(dest=self._control_target_q[:, : self.n_coords], src=self.ik_joint_q)

    def _step_frame(self) -> None:
        self.sim.step(render=False)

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
        up front and the batch is stepped together. Each world's complete state
        is captured after its own path and settle duration; extra steps while a
        neighbour finishes are discarded at the batch boundary. ``on_frame`` sees
        the live batch during execution; observations use the completed states.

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

        # Snapshot on device at each world's deadline, not at the slowest world's deadline.
        arrays = [
            self.state_0.body_q,
            self.state_0.body_qd,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.ik_joint_q.flatten(),
            self._control_target_q.flatten(),
        ]
        completed = [wp.empty_like(array) for array in arrays]
        deadlines = np.array([len(path) for path in paths]) + cfg.settle_frames
        for frame in range(frames + cfg.settle_frames):
            if frame < frames:
                self._set_target(targets[:, frame], quats[:, frame])
            self._step_frame()
            for world in np.flatnonzero(deadlines == frame + 1):
                for array, saved in zip(arrays, completed, strict=True):
                    stride = array.size // self.world_count
                    wp.copy(
                        saved,
                        array,
                        dest_offset=int(world) * stride,
                        src_offset=int(world) * stride,
                        count=stride,
                    )
            if on_frame is not None:
                on_frame()

        for array, saved in zip(arrays, completed, strict=True):
            wp.copy(array, saved)
        # The solver must not warm-start the next push from discarded extra steps.
        self.manager.invalidate_body_state()
        self.manager.forward()
        self._tip = targets[:, -1]

    # -- rendering --------------------------------------------------------------

    def render(self, view: str = "obs") -> np.ndarray:
        """Render all worlds lazily through Isaac Lab's lightweight Newton renderer."""
        camera = self._camera(view)
        self._renderer.render(camera["data"])
        return camera["image"].warp.numpy()[..., :3].copy()

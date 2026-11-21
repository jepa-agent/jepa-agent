"""Collect the experimental Isaac Lab native-cable preview.

Run in the documented Isaac Lab development runtime; this is separate from the
planar-chain ``isaaclab_rope`` AgentEnv and does not promise replay equivalence.
"""

import argparse
import copy
import hashlib
import inspect
import math
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np

from jepa_agent.envs.isaaclab import require_isaaclab
from jepa_agent.envs.isaaclab.cable_preview.contract import (
    make_outgoing,
    sample_push,
    validate_trajectory,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--pushes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 32 or args.pushes < 1:
        parser.error("episodes must be 1..32 and pushes positive")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    if args.out.exists():
        raise FileExistsError(args.out)
    require_isaaclab()

    import imageio.v2 as iio
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.shapes.shapes import spawn_capsule
    from isaaclab.utils import configclass
    from isaaclab.utils.math import quat_apply
    from isaaclab_newton.physics import NewtonManager
    from isaaclab_tasks.core.lift.config.franka_soft.franka_cable_env_cfg import (
        FrankaCableCameraEnvCfg,
    )
    from isaaclab_tasks.utils.hydra import resolve_presets
    from PIL import Image, ImageDraw
    from pxr import Gf, UsdGeom, UsdPhysics

    def spawn_robot(prim_path, cfg, **kwargs):
        prim = spawn_from_usd(prim_path, cfg, **kwargs)
        stage = prim.GetStage()
        hands = [
            p
            for p in stage.Traverse()
            if p.GetName() == "panda_hand" and p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if not hands:
            raise RuntimeError("No hand rigid body for push stick")
        for hand in hands:
            robot_path = str(hand.GetPath()).split("/Geometry/")[0]
            path = robot_path + "/PushStick"
            if not stage.GetPrimAtPath(path):
                transform = UsdGeom.XformCache().GetLocalToWorldTransform(hand)
                t = transform.Transform(Gf.Vec3d(0, 0, 0.15))
                q = transform.ExtractRotationQuat()
                v = q.GetImaginary()
                spawn_capsule(
                    path,
                    sim_utils.CapsuleCfg(
                        radius=0.008,
                        height=0.10,
                        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
                        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.95, 0.65, 0.08)
                        ),
                    ),
                    translation=tuple(t),
                    orientation=(v[0], v[1], v[2], q.GetReal()),
                )
                joint = UsdPhysics.FixedJoint.Define(stage, robot_path + "/StickJoint")
                joint.CreateBody0Rel().SetTargets([hand.GetPath()])
                joint.CreateBody1Rel().SetTargets([path])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.15))
                joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
                joint.CreateLocalRot0Attr().Set(Gf.Quatf(1))
                joint.CreateLocalRot1Attr().Set(Gf.Quatf(1))
        return prim

    @configclass
    class Empty:
        pass

    base = resolve_presets(
        FrankaCableCameraEnvCfg(), {"newton_mjwarp_vbd_proxy", "newton_renderer", "ik"}
    )
    scene = base.scene
    scene.num_envs = args.episodes
    scene.ee_frame = None
    scene.robot.spawn.func = spawn_robot
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

    scene.robot.spawn.rigid_props = [
        scene.robot.spawn.rigid_props,
        MujocoRigidBodyCfg(gravcomp=1.0),
    ]
    scene.sky_light.spawn.texture_file = None
    scene.cable.spawn.positions = [(0.26 * i / 12, 0, 0) for i in range(13)]
    scene.cable.init_state.pos = (0.39, 0, 0.009)
    scene.cable.spawn.physics_material.bend_stiffness = 1e4
    scene.cable.spawn.physics_material.twist_stiffness = 0.0
    base.sim.physics.solver_cfg.entries[1].solver_cfg.friction_epsilon = 1e-2
    base.sim.physics.solver_cfg.proxies[0].bodies.append(r"/World/envs/env_.*/Robot/PushStick")
    scene.table.spawn.physics_material.static_friction = 0.4
    scene.table.spawn.physics_material.dynamic_friction = 0.4
    # The fixed tool link is explicitly included in the cable-solver proxy above.
    base.actions.arm_action.body_offset.pos = [0, 0, 0.208]
    base.actions.arm_action.controller.ik_params = {"lambda_val": 0.1}
    base.actions.gripper_action.close_command_expr = {"panda_finger_joint1": 0.0}
    scene.scene_camera = copy.deepcopy(scene.base_camera)
    scene.scene_camera.prim_path = "{ENV_REGEX_NS}/SceneCamera"
    scene.scene_camera.width = 336
    scene.scene_camera.height = 336
    scene.scene_camera.update_period = 0.1
    scene.base_camera.width = 224
    scene.base_camera.height = 224
    scene.base_camera.update_period = 0.1
    scene.base_camera.offset.pos = (0.53, 0, 0.70)
    scene.base_camera.offset.rot = (0, 0, 0, 1)
    scene.base_camera.offset.convention = "opengl"
    scene.base_camera.spawn.focal_length = 30.0
    cfg = ManagerBasedEnvCfg(
        scene=scene,
        actions=base.actions,
        observations=Empty(),
        decimation=2,
        seed=args.seed,
        sim=SimulationCfg(
            dt=1 / 120, render_interval=12, device="cuda:0", physics=base.sim.physics
        ),
    )
    cfg.sim.physics.default_shape_cfg.mu = 0.4
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "episodes").mkdir()
    started = time.time()
    with launch_simulation(cfg, {"headless": True, "device": "cuda:0", "visualizer": []}):
        env = ManagerBasedEnv(cfg)
        writers = []
        with ExitStack() as cleanup:
            cleanup.callback(env.close)
            from jepa_agent.envs.isaaclab.cable_preview.drag import register

            register(NewtonManager)
            env.reset()
            n = args.episodes
            cable = env.scene["cable"]
            robot = env.scene["robot"]
            origins = env.scene.env_origins
            home = torch.tensor([0.35, -0.30, 0.28], device=env.device).repeat(n, 1)
            pos = home.clone()
            command = torch.zeros((n, 8), device=env.device)
            command[:, 3] = 1.0  # xyzw: 180 degrees about X, tool points downward
            command[:, 7] = -1.0
            hand_idx = robot.find_bodies("panda_hand")[0][0]
            offset = torch.tensor([0, 0, 0.208], device=env.device).repeat(n, 1)

            def tip():
                return (
                    robot.data.body_pos_w.torch[:, hand_idx]
                    + quat_apply(robot.data.body_quat_w.torch[:, hand_idx], offset)
                    - origins
                )

            def rgb(sensor, force=False):
                if force:
                    env.scene[sensor].update(0, force_recompute=True)
                return env.scene[sensor].data.output["rgb"].torch.cpu().numpy()[..., :3].copy()

            def cable_local():
                p = cable.data.segment_pose_w.torch.clone()
                p[:, :, :3] -= origins[:, None, :]
                return p.cpu().numpy()

            def state():
                return np.concatenate(
                    [
                        cable_local().reshape(n, -1),
                        cable.data.segment_velocity_w.torch.cpu().numpy().reshape(n, -1),
                        robot.data.joint_pos.torch.cpu().numpy(),
                        robot.data.joint_vel.torch.cpu().numpy(),
                    ],
                    axis=1,
                )

            rngs = [np.random.default_rng(args.seed + i) for i in range(n)]
            poses = cable.data.default_segment_pose_w.torch.clone()
            default = poses[0].clone()
            default[:, :3] -= origins[0]
            center = default[:, :3].mean(0)
            for i, rng in enumerate(rngs):
                yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
                q = torch.tensor(
                    [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)], device=env.device, dtype=torch.float32
                )
                shift = torch.tensor(
                    [rng.uniform(-0.025, 0.025), rng.uniform(-0.08, 0.08), 0], device=env.device
                )
                poses[i, :, :3] = (
                    quat_apply(q.repeat(12, 1), default[:, :3] - center)
                    + center
                    + shift
                    + origins[i]
                )
                from isaaclab.utils.math import quat_mul

                poses[i, :, 3:] = quat_mul(q.repeat(12, 1), default[:, 3:])
            cable.write_segment_pose_to_sim_index(segment_pose=poses)
            cable.write_segment_velocity_to_sim_index(
                segment_velocity=torch.zeros_like(cable.data.segment_velocity_w.torch)
            )
            command[:, :3] = home
            for _ in range(1200):
                env.step(command)
            env.sim.render()
            env.scene.update(0)
            initial = state()
            if initial.shape != (n, 174) or not np.isfinite(initial).all():
                raise RuntimeError(
                    "runtime returned an incompatible or nonfinite cable/robot state"
                )
            print("PREVIEW READY", n, "state dim", initial.shape[1], flush=True)

            solver = NewtonManager._solver
            contacts = solver.get_proxy_contacts("rigid", "cable")
            if contacts is None:
                raise RuntimeError("runtime does not expose the rigid/cable proxy contact buffer")
            model = NewtonManager.get_model()
            # Proxy contacts use parent/global shape indices (verified from solver source).
            labels = model.shape_label
            stick = np.array(["PushStick" in label for label in labels])
            rope = np.array(["/Cable" in label for label in labels])
            worlds = model.shape_world.numpy()
            print(
                "CONTACT MAP",
                int(stick.sum()),
                int(rope.sum()),
                "buffer",
                type(contacts).__name__,
                flush=True,
            )
            idle_before = cable_local()[:, :, :3].copy()
            for _ in range(300):
                env.step(command)
            idle_after = cable_local()[:, :, :3].copy()
            initial = state()
            idle_drift = np.linalg.norm(idle_after - idle_before, axis=-1).mean(1)
            if idle_drift.max() >= 0.002:
                raise RuntimeError(f"excessive idle drift over 5 seconds: {idle_drift} m")
            print("max idle drift (mm):", float(idle_drift.max()) * 1000, flush=True)
            frame_rows = [rgb("base_camera", force=True)]
            state_rows = [initial]
            all_actions = []
            metrics = []
            video_counts = np.zeros(n, dtype=int)
            for i in range(n):
                path = args.out / "episodes" / f"{i:03d}"
                path.mkdir()
                writers.append(
                    iio.get_writer(
                        str(path / "rollout.mp4"),
                        fps=10,
                        codec="libx264",
                        quality=7,
                        macro_block_size=2,
                        ffmpeg_params=["-threads", "1", "-filter_threads", "1"],
                    )
                )
                cleanup.callback(writers[-1].close)
                Image.fromarray(frame_rows[0][i]).save(path / "initial.png")
            ticks = 0
            video_push = 0
            phase = "settled"
            contact_mask = np.zeros(n, bool)

            def capture():
                obs = rgb("base_camera")
                wide = rgb("scene_camera")
                for i, w in enumerate(writers):
                    canvas = Image.new("RGB", (672, 366), (17, 24, 39))
                    canvas.paste(Image.fromarray(wide[i]), (0, 30))
                    canvas.paste(Image.fromarray(obs[i]).resize((336, 336)), (336, 30))
                    ImageDraw.Draw(canvas).text(
                        (10, 9),
                        f"Episode {i:02d} | push {video_push:02d}/{args.pushes} | "
                        f"{phase} | collision: {bool(contact_mask[i])}",
                        fill="white",
                    )
                    w.append_data(np.asarray(canvas))
                    video_counts[i] += 1

            def check_contacts():
                count = int(contacts.rigid_contact_count.numpy()[0])
                if count == 0:
                    return
                s0 = contacts.rigid_contact_shape0.numpy()[:count]
                s1 = contacts.rigid_contact_shape1.numpy()[:count]
                valid = (s0 >= 0) & (s1 >= 0) & (s0 < len(labels)) & (s1 < len(labels))
                s0, s1 = s0[valid], s1[valid]
                match = (stick[s0] & rope[s1]) | (rope[s0] & stick[s1])
                if match.any():
                    ids = worlds[np.where(stick[s0[match]], s0[match], s1[match])]
                    contact_mask[ids[ids >= 0]] = True

            def move(target, speed, hold=0, monitor=False):
                nonlocal pos, ticks
                steps = max(
                    1,
                    math.ceil(
                        float(torch.linalg.vector_norm(target - pos, dim=1).max()) / (speed / 60)
                    ),
                )
                begin = pos.clone()
                for k in range(steps + hold):
                    command[:, :3] = begin + (target - begin) * min((k + 1) / steps, 1)
                    env.step(command)
                    ticks += 1
                    if monitor:
                        check_contacts()
                    if ticks % 6 == 0:
                        capture()
                pos = target.clone()

            capture()
            for t in range(args.pushes):
                video_push = t + 1
                before = cable_local()[:, :, :3]
                actions = np.stack([sample_push(rng, before[i]) for i, rng in enumerate(rngs)])
                contact_mask[:] = False
                xy = torch.tensor(actions.reshape(n, 2, 2), device=env.device)
                target = home.clone()
                target[:, :2] = xy[:, 0]
                phase = "approach"
                move(target, 0.3)
                target = target.clone()
                target[:, 2] = 0.005
                phase = "descend"
                move(target, 0.18, hold=12, monitor=True)
                target = target.clone()
                target[:, :2] = xy[:, 1]
                phase = "sweep"
                move(target, 0.04, hold=12, monitor=True)
                target = target.clone()
                target[:, 2] = 0.26
                phase = "retract"
                move(target, 0.25, monitor=True)
                phase = "return home"
                move(home, 0.3, hold=60)
                phase = "settled"
                env.sim.render()
                env.scene.update(0)
                current = state()
                if not np.isfinite(current).all():
                    raise RuntimeError(f"nonfinite state at push {t}")
                after = cable_local()[:, :, :3]
                distances = np.linalg.norm(before[:, :, None, :] - after[:, None, :, :], axis=-1)
                chamfer = distances.min(1).mean(1) + distances.min(2).mean(1)
                home_error = torch.linalg.vector_norm(tip() - home, dim=1).cpu().numpy()
                row = {
                    "push": t,
                    "collision_detected": contact_mask.tolist(),
                    "chamfer_m": chamfer.tolist(),
                    "home_tip_error_m": home_error.tolist(),
                    "end_time_s": ticks / 60,
                }
                metrics.append(row)
                all_actions.append(actions)
                state_rows.append(current)
                frame_rows.append(rgb("base_camera", force=True))
                capture()
                print(
                    "PUSH",
                    t + 1,
                    "contacts",
                    int(contact_mask.sum()),
                    "/",
                    n,
                    "median motion mm",
                    round(float(np.median(chamfer)) * 1000, 2),
                    "max home error mm",
                    round(float(home_error.max()) * 1000, 1),
                    "elapsed",
                    round(time.time() - started, 1),
                    flush=True,
                )
                write_json(
                    args.out / "progress.json",
                    {"completed_pushes": t + 1, "pushes": args.pushes, "episodes": n},
                )
            for writer in writers:
                writer.close()
            frames = np.stack(frame_rows, axis=1)
            states = np.stack(state_rows, axis=1)
            actions = np.stack(all_actions, axis=1)
            entries = []
            for i in range(n):
                path = args.out / "episodes" / f"{i:03d}"
                episode_actions = make_outgoing(actions[i])
                arrays = dict(
                    frames=frames[i],
                    actions=episode_actions,
                    states=states[i],
                    proprio=states[i, :, -18:],
                    timestamps_s=np.array([0] + [m["end_time_s"] for m in metrics]),
                )
                validate_trajectory(arrays)
                np.savez_compressed(path / "trajectory.npz", **arrays)
                Image.fromarray(frames[i, -1]).save(path / "final.png")
                for t, frame in enumerate(frames[i]):
                    Image.fromarray(frame).save(path / f"frame_{t:02d}.png")
                per_push = [
                    {
                        "push": m["push"] + 1,
                        "collision_detected": m["collision_detected"][i],
                        "chamfer_m": m["chamfer_m"][i],
                        "home_tip_error_m": m["home_tip_error_m"][i],
                        "end_time_s": m["end_time_s"],
                    }
                    for m in metrics
                ]
                entry = {
                    "id": i,
                    "seed": args.seed + i,
                    "pushes": args.pushes,
                    "rows": args.pushes + 1,
                    "contacts": sum(m["collision_detected"] for m in per_push),
                    "mean_motion_mm": float(np.mean([m["chamfer_m"] for m in per_push])) * 1000,
                    "duration_s": ticks / 60,
                    "video_frames": int(video_counts[i]),
                    "metrics": per_push,
                }
                write_json(path / "metadata.json", entry)
                entries.append(entry)
            manifest = {
                "format": "isaaclab-rope-preview-v1",
                "backend": "Isaac Lab Newton MJWarp + VBD proxy coupled native cable",
                "versions": {
                    name: version(name)
                    for name in ["isaaclab", "newton", "warp-lang", "torch", "imageio"]
                },
                "source_sha256": {
                    "collector": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "upstream_cable_config": hashlib.sha256(
                        Path(inspect.getfile(FrankaCableCameraEnvCfg)).read_bytes()
                    ).hexdigest(),
                },
                "episodes": entries,
                "action": "outgoing [x_start,y_start,x_end,y_end] metres, final row zero",
                "state": (
                    "12 segment poses (xyz+xyzw), 12 segment velocities (linear+angular), "
                    "9 robot joint positions, 9 joint velocities; env-local positions"
                ),
                "proprio": "actual robot joint positions and velocities (18 floats)",
                "initial_settle_s": 20.0,
                "dt": 1 / 120,
                "idle_drift_m_over_5s": idle_drift.tolist(),
                "substeps": cfg.sim.physics.num_substeps,
                "control_dt": 1 / 60,
                "video_fps": 10,
                "contact": (
                    "narrow-phase tool/cable collision candidates sampled each control step "
                    "during descent/sweep/retraction, not a force measurement"
                ),
                "cable_viscous_drag": {"linear_rate_per_s": 20, "angular_rate_per_s": 200},
                "limitations": [
                    "Temporary preview; replay equivalence not established.",
                    "Native coupled solver standard contact-force sensor unsupported.",
                ],
                "wall_seconds": time.time() - started,
            }
            write_json(args.out / "scene_config.json", cfg.to_dict())
            write_json(args.out / "manifest.json", manifest)
            print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()

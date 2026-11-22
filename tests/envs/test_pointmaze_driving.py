"""Headless driving contract and physics regressions; no GL context."""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from jepa_agent.envs.pointmaze.driving import DrivingDiagnostics, ReflexConfig, ReflexDrive
from jepa_agent.envs.pointmaze.env import WALL, PointMazeEnv
from jepa_agent.envs.pointmaze.geometry import MazeGeometry
from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

pytestmark = pytest.mark.env


@pytest.fixture
def driving():
    maze = "\\".join(["#" * 30] + ["#" + "O" * 28 + "#"] * 10 + ["#" * 30])
    env = PointMazeEnv(view="egocentric", maze_scale=2, maze_spec=maze)
    yield env
    env.close()


def test_default_contract_and_validation(driving):
    env = driving
    assert env.action_mode == "unicycle" and not env.forward_only
    np.testing.assert_array_equal(env.action_low, [-1, -1])
    assert env.agent_radius == 0.25 and env.ego_cam_back == 0.1
    assert env.motor_gear == 200 and env.damping_scale == 20
    env.set_state(np.array([10, 10, -3, 2, 0]))
    env.step(np.array([-100, 0]))
    assert env.data.qvel[0] < 0
    assert env.data.qvel[1] == 0
    for action in ([np.nan, 0], [0, np.inf], [1], [[1, 0]]):
        with pytest.raises(ValueError, match="finite vector"):
            env.step(np.array(action))


@pytest.mark.parametrize("heading", [0, np.pi / 4, np.pi / 2])
def test_speed_cap_isotropic_and_per_tick(driving, heading):
    env = driving
    direction = np.array([np.cos(heading), np.sin(heading)])
    env.set_state(np.r_[10, 10, 100 * direction, heading])
    start = env.data.qpos.copy()
    env.step(np.array([1, 0]))
    assert np.linalg.norm(env.data.qvel) == pytest.approx(10)
    assert np.linalg.norm(env.data.qpos - start) == pytest.approx(0.5)


def test_stopping_and_turning_in_place(driving):
    env = driving
    env.set_state(np.array([10, 10, 6, 0, 0]))
    for _ in range(20):
        env.step(np.zeros(2))
    assert np.linalg.norm(env.data.qvel) < 0.1
    env.set_state(np.array([10, 10, 0, 0, 0]))
    for _ in range(10):
        env.step(np.array([0, 1]))
    np.testing.assert_array_equal(env.data.qpos, [10, 10])
    assert abs(env.heading) == pytest.approx(np.pi)


@pytest.mark.parametrize("incidence", [30, 45, 60])
def test_native_contact_suppresses_sliding_and_allows_escape(driving, incidence):
    env = driving
    heading = np.pi - np.deg2rad(incidence)
    distances = []
    for x in (0.851, 10):
        env.set_state(np.array([x, 20, 0, 0, heading]))
        for _ in range(20):
            env.step(np.array([0.6, 0]))
        distances.append(env.data.qpos[1] - 20)
    assert distances[0] < 0.25 * distances[1]
    env.set_state(np.array([0.851, 20, 0, 0, 0]))
    for _ in range(10):
        env.step(np.array([0.6, 0]))
    assert env.data.qpos[0] > 1.5
    assert np.all(env.model.pair_dim == 3)
    assert np.all(env.model.pair_friction[:, :2] == 1)
    assert env.model.geom("ground").condim == 1


def test_corner_and_deterministic_replay(driving):
    env = driving
    initial = np.array([0.85, 0.85, 0, 0, -3 * np.pi / 4])
    actions = np.random.RandomState(4).uniform([0, -1], [1, 1], (100, 2))
    traces = []
    for _ in range(2):
        env._mujoco.mj_resetData(env.model, env.data)
        env.set_state(initial)
        trace = []
        for action in actions:
            env.step(action)
            assert np.isfinite(env.data.qpos).all()
            assert env.geometry.clearance(env.data.qpos) > -0.03
            trace.append(env._get_obs()["proprio"])
        traces.append(trace)
    np.testing.assert_array_equal(traces[0], traces[1])


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
def test_scaled_walls_decals_and_uniform_sampler(maze):
    wrapper = PointMazeAgentEnv(maze=maze, view="egocentric", maze_scale=2, wall_style="unique")
    env = wrapper.env
    try:
        for w, h in np.argwhere(env.maze_arr == WALL):
            wall = env.model.geom(f"wall_{w}_{h}")
            np.testing.assert_array_equal(wall.pos[:2], 2 * (np.array([w, h]) + 1))
            np.testing.assert_array_equal(wall.size, [1, 1, 0.2])
            np.testing.assert_array_equal(env.model.geom(f"wall_visual_{w}_{h}").size, [1, 1, 0.6])
        face = env.wall_faces[0]
        decal = env.model.geom(face.name + "_0")
        np.testing.assert_allclose(
            decal.pos[:2], 2 * (np.array(face.cell) + 1) + 2 * 0.5007 * np.array(face.normal)
        )
        states = np.array([wrapper.sample_random_start_state(seed) for seed in range(1000)])
        assert all(env.geometry.clearance(xy) >= 0.1 - 1e-12 for xy in states[:, :2])
        np.testing.assert_array_equal(states[:, 2:4], 0)
        assert abs(np.mean(np.exp(1j * states[:, 4]))) < 0.1
        cells = np.floor(states[:, :2] / 2 + 0.7).astype(int)
        counts = [np.sum(np.all(cells == cell, axis=1)) for cell in env.geometry.cells]
        assert min(counts) > 0.4 * 1000 / len(counts)
    finally:
        wrapper.close()


def test_radius_independent_mass():
    envs = [
        PointMazeEnv(view="egocentric", agent_radius=r, ego_cam_back=0) for r in (0.1, 0.25, 0.35)
    ]
    try:
        masses = [env.model.body("particle").mass[0] for env in envs]
        np.testing.assert_allclose(masses, 4 * np.pi / 3)
    finally:
        for env in envs:
            env.close()


def test_reflex_and_diagnostics(driving):
    env = driving
    env.set_state(np.array([10, 10, 0, 0, 0]))
    policy = ReflexDrive(np.random.RandomState(12))
    diagnostics = DrivingDiagnostics()
    for _ in range(400):
        action = policy.action(env)
        assert np.all(action >= env.action_low) and np.all(action <= env.action_high)
        env.step(action)
        diagnostics.record(env, action)
    report = diagnostics.summary(env)
    assert report["raw_steps"] == 400
    assert 0 <= report["wall_contact_share"] <= 1
    assert report["speed_quantiles"]["p100"] <= 10 + 1e-10
    assert sum(report["action_marginal_histograms"][0]) == 400
    assert sum(map(sum, report["action_joint_histogram"])) == 400


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
def test_no_burst_rollout_keeps_moving(maze):
    wrapper = PointMazeAgentEnv(maze=maze, view="egocentric", wall_style="uniform", maze_scale=2)
    try:
        env = wrapper.env
        env.return_value = "state"
        env.seed(1)
        env.set_init_state(wrapper.sample_random_start_state(1))
        env.reset()
        policy = ReflexDrive(np.random.RandomState(1), ReflexConfig(burst_probability=0))
        speeds = []
        streak = 0
        for _ in range(4000):
            action = policy.action(env)
            assert np.all(action >= env.action_low) and np.all(action <= env.action_high)
            env.step(action)
            speed = np.linalg.norm(env.data.qvel)
            speeds.append(speed)
            streak = streak + 1 if speed < 0.1 else 0
            assert streak <= 50
        assert np.mean(speeds) > 2.0
        assert env._renderer is None
    finally:
        wrapper.close()


@pytest.mark.parametrize("xy", [[1.249, 0], [1.2, 1.2]])
def test_overlap_rays_allow_outward_motion(xy):
    geometry = MazeGeometry(np.ones((1, 1), dtype=bool), scale=2, offset=0)
    heading = np.arctan2(xy[1], xy[0])
    # Both small contact penetration and conservative expanded-box corners.
    assert geometry.rays(xy, heading)[4] == 4
    assert geometry.rays(xy, heading + np.pi)[4] == 0


def test_escape_commits_to_opening_and_pause_is_bounded(driving):
    env = driving
    env.set_state(np.array([10, 10, 0, 0, 0]))
    config = ReflexConfig(burst_probability=0, stop_probability=0, turn_probability=0)
    policy = ReflexDrive(np.random.RandomState(0), config)
    policy.escape, policy.target, policy.hold = 1, np.pi, 20
    np.testing.assert_array_equal(policy.action(env), [config.thrust_mean, 0])
    assert policy.escape == 0 and policy.target == env.heading
    policy.pause, policy.pause_turn = 3, 1
    env.data.qvel[:] = [1, 0]
    for _ in range(3):
        np.testing.assert_array_equal(policy.action(env), [0, 0])
    assert policy.pause == 0


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
def test_topdown_frozen_xml_trajectory_and_rng_parity(maze):
    import json
    from pathlib import Path

    import mujoco

    root = Path(__file__).parent / "fixtures"
    reference = mujoco.MjModel.from_xml_path(str(root / f"pointmaze_{maze}.xml"))
    data = mujoco.MjData(reference)
    wrapper = PointMazeAgentEnv(maze=maze)
    env = wrapper.env
    try:
        for seed, (start, goal) in enumerate(
            json.loads((root / "pointmaze_samples.json").read_text())[maze]
        ):
            np.testing.assert_allclose(
                wrapper.sample_random_start_state(seed), start, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                wrapper.sample_random_goal_state(seed, np.array(start)), goal, rtol=0, atol=1e-12
            )
        initial = np.array([0.8, 0.8, 0.1, -0.2])
        env.set_state(initial)
        data.qpos[:], data.qvel[:] = initial[:2], initial[2:]
        mujoco.mj_forward(reference, data)
        for action in np.random.RandomState(44).uniform(-2, 2, (100, 2)):
            data.qvel[:] = np.clip(data.qvel, -5, 5)
            mujoco.mj_forward(reference, data)
            data.ctrl[:] = np.clip(action, -1, 1)
            mujoco.mj_step(reference, data, nstep=5)
            env.step(action)
            np.testing.assert_array_equal(env.data.qpos, data.qpos)
            np.testing.assert_array_equal(env.data.qvel, data.qvel)
    finally:
        wrapper.close()


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_ego_near_plane_inside_agent(maze, scale):
    import math

    from jepa_agent.envs.pointmaze.env import EGO_ZNEAR, MAZE_SPECS, PointMazeEnv

    env = PointMazeEnv(maze_spec=MAZE_SPECS[maze], view="egocentric", maze_scale=scale)
    absolute = env.model.vis.map.znear * env.model.stat.extent
    assert absolute == pytest.approx(EGO_ZNEAR)
    # The near-plane corner must stay inside the agent's body for the widest field of view.
    half = absolute * math.tan(math.radians(env.ego_fovy / 2))
    assert math.hypot(half, half) < env.agent_radius


def test_drive_sequence_independent_of_maze():
    from jepa_agent.envs.pointmaze.driving import Drive

    sequences = []
    for maze in ("u_maze", "medium"):
        wrapper = PointMazeAgentEnv(maze=maze, view="egocentric", maze_scale=2)
        try:
            env = wrapper.env
            env.return_value = "state"
            env.seed(0)
            env.set_init_state(wrapper.sample_random_start_state(0))
            env.reset()
            policy = Drive(np.random.RandomState(0))
            actions = []
            for _ in range(500):
                action = policy.action(env)
                env.step(action)
                actions.append(action)
            sequences.append(actions)
            assert env._renderer is None
        finally:
            wrapper.close()
    np.testing.assert_array_equal(sequences[0], sequences[1])

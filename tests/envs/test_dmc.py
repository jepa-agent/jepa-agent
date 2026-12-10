import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("dm_control")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.dmc.ball_in_cup import DMCBallInCupAgentEnv
from jepa_agent.envs.dmc.cartpole import DMCCartpoleAgentEnv
from jepa_agent.envs.dmc.reacher import (
    DMCReacherAgentEnv,
    _floor_texels,
    _mujoco_anchors_at_corner,
    _roll_floor_texture,
)
from jepa_agent.envs.dmc.spec import (
    BALL_SUCCESS_DIST,
    CART_SUCCESS_DIST,
    CUP_SUCCESS_DIST,
    FINGERTIP_SUCCESS_DIST,
    JOINT_SUCCESS_DIST,
    POLE_ANGLE_SUCCESS_DIST,
)
from jepa_agent.envs.registration import make_env

pytestmark = pytest.mark.env


def test_reacher_identity_and_target_are_explicit() -> None:
    env = DMCReacherAgentEnv(render_size=16)
    try:
        assert isinstance(env, AgentEnv)
        assert env.action_dim == 2
        np.testing.assert_array_equal(env.action_low, [-1.0, -1.0])
        np.testing.assert_array_equal(env.action_high, [1.0, 1.0])
        target_id = env.env.physics.model.name2id("target", "geom")
        np.testing.assert_array_equal(env.env.physics.model.geom_rgba[target_id], [0, 0, 0, 0])
    finally:
        env.close()


def test_random_visual_state_goals_are_deterministic_and_valid() -> None:
    env = DMCReacherAgentEnv(render_size=16)
    try:
        init = env.sample_random_start_state(seed=7)
        goal = env.sample_random_goal_state(seed=7, start_state=init)
        init_again = env.sample_random_start_state(seed=7)
        goal_again = env.sample_random_goal_state(seed=7, start_state=init_again)
        np.testing.assert_array_equal(init, init_again)
        np.testing.assert_array_equal(goal, goal_again)
        assert init.shape == goal.shape == (4,)
        assert -np.pi <= init[0] <= np.pi
        wrist_id = env.env.physics.model.name2id("wrist", "joint")
        wrist_lo, wrist_hi = env.env.physics.model.jnt_range[wrist_id]
        assert wrist_lo <= init[1] <= wrist_hi
        np.testing.assert_array_equal(init[2:], [0.0, 0.0])
        assert not np.array_equal(init, goal)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("env_cls", "state_dim", "action_dim"),
    [(DMCCartpoleAgentEnv, 4, 1), (DMCBallInCupAgentEnv, 8, 2)],
)
def test_new_task_identity_and_random_states(env_cls, state_dim, action_dim) -> None:
    env = env_cls(render_size=16)
    try:
        assert env.state_dim == state_dim
        assert env.action_dim == action_dim
        np.testing.assert_array_equal(env.action_low, np.full(action_dim, -1.0))
        np.testing.assert_array_equal(env.action_high, np.full(action_dim, 1.0))
        init = env.sample_random_start_state(seed=7)
        goal = env.sample_random_goal_state(seed=7, start_state=init)
        init_again = env.sample_random_start_state(seed=7)
        goal_again = env.sample_random_goal_state(seed=7, start_state=init_again)
        np.testing.assert_array_equal(init, init_again)
        np.testing.assert_array_equal(goal, goal_again)
        assert init.shape == goal.shape == (state_dim,)
        assert not np.array_equal(init, goal)
    finally:
        env.close()


@pytest.fixture(scope="module")
def success_env():
    env = DMCReacherAgentEnv(render_size=16)
    yield env
    env.close()


class TestSuccessCriterion:
    """Pose success: wrapped joint L2 < .2 rad and fingertip L2 < .05 m."""

    def test_exact_pose_succeeds_despite_velocity(self, success_env) -> None:
        goal = np.array([0.4, -0.8, 0.0, 0.0])
        cur = np.array([0.4, -0.8, 8.0, -8.0])
        result = success_env.evaluate(cur, goal)
        assert result.success
        assert result.metrics["joint_dist"] == pytest.approx(0.0)
        assert result.metrics["fingertip_dist"] == pytest.approx(0.0)
        assert result.metrics["velocity_dist"] > 0

    def test_joint_threshold_is_strict(self, success_env) -> None:
        goal = np.zeros(4)
        inside = success_env.evaluate(np.array([JOINT_SUCCESS_DIST - 1e-3, 0, 0, 0]), goal)
        outside = success_env.evaluate(np.array([JOINT_SUCCESS_DIST + 1e-3, 0, 0, 0]), goal)
        assert inside.success
        assert not outside.success
        assert inside.metrics["fingertip_dist"] < FINGERTIP_SUCCESS_DIST

    def test_joint_angles_wrap(self, success_env) -> None:
        goal = np.array([np.pi - 0.05, 0.0, 0.0, 0.0])
        cur = np.array([-np.pi + 0.05, 0.0, 0.0, 0.0])
        result = success_env.evaluate(cur, goal)
        assert result.success
        assert result.metrics["joint_dist"] == pytest.approx(0.1)


@pytest.fixture(scope="module")
def cartpole_success_env():
    env = DMCCartpoleAgentEnv(render_size=16)
    yield env
    env.close()


class TestCartpoleSuccessCriterion:
    """Pose success ignores velocity and wraps the pole angle."""

    def test_exact_pose_succeeds_despite_velocity(self, cartpole_success_env) -> None:
        goal = np.array([0.4, -0.8, 0.0, 0.0])
        cur = np.array([0.4, -0.8, 8.0, -8.0])
        result = cartpole_success_env.evaluate(cur, goal)
        assert result.success
        assert result.metrics["velocity_dist"] > 0

    def test_thresholds_are_strict(self, cartpole_success_env) -> None:
        goal = np.zeros(4)
        inside = cartpole_success_env.evaluate(
            np.array([CART_SUCCESS_DIST - 1e-3, POLE_ANGLE_SUCCESS_DIST - 1e-3, 0, 0]),
            goal,
        )
        outside_cart = cartpole_success_env.evaluate(
            np.array([CART_SUCCESS_DIST + 1e-3, 0, 0, 0]), goal
        )
        outside_angle = cartpole_success_env.evaluate(
            np.array([0, POLE_ANGLE_SUCCESS_DIST + 1e-3, 0, 0]), goal
        )
        assert inside.success
        assert not outside_cart.success
        assert not outside_angle.success

    def test_pole_angle_wraps(self, cartpole_success_env) -> None:
        goal = np.array([0.0, np.pi - 0.025, 0.0, 0.0])
        cur = np.array([0.0, -np.pi + 0.025, 0.0, 0.0])
        result = cartpole_success_env.evaluate(cur, goal)
        assert result.success
        assert result.metrics["pole_angle_dist"] == pytest.approx(0.05)


@pytest.fixture(scope="module")
def ball_in_cup_success_env():
    env = DMCBallInCupAgentEnv(render_size=16)
    yield env
    env.close()


class TestBallInCupSuccessCriterion:
    """Pose success compares cup and ball positions but ignores velocity."""

    def test_exact_pose_succeeds_despite_velocity(self, ball_in_cup_success_env) -> None:
        goal = np.zeros(8)
        cur = np.array([0, 0, 0, 0, 4, -4, 8, -8], dtype=np.float64)
        result = ball_in_cup_success_env.evaluate(cur, goal)
        assert result.success
        assert result.metrics["velocity_dist"] > 0

    def test_thresholds_are_strict(self, ball_in_cup_success_env) -> None:
        goal = np.zeros(8)
        inside = ball_in_cup_success_env.evaluate(
            np.array([CUP_SUCCESS_DIST - 1e-3, 0, BALL_SUCCESS_DIST - 1e-3, 0, 0, 0, 0, 0]),
            goal,
        )
        outside_cup = ball_in_cup_success_env.evaluate(
            np.array([CUP_SUCCESS_DIST + 1e-3, 0, 0, 0, 0, 0, 0, 0]), goal
        )
        outside_ball = ball_in_cup_success_env.evaluate(
            np.array([0, 0, BALL_SUCCESS_DIST + 1e-3, 0, 0, 0, 0, 0]), goal
        )
        assert inside.success
        assert not outside_cup.success
        assert not outside_ball.success


def test_dynamics_shift_scales_mass_inertia_and_damping() -> None:
    base = DMCReacherAgentEnv(render_size=16)
    shifted = DMCReacherAgentEnv(
        render_size=16,
        density_scale=2.0,
        damping_scale=3.0,
    )
    try:
        for body in ("arm", "hand", "finger"):
            base_id = base.env.physics.model.name2id(body, "body")
            shifted_id = shifted.env.physics.model.name2id(body, "body")
            assert shifted.env.physics.model.body_mass[shifted_id] == pytest.approx(
                2 * base.env.physics.model.body_mass[base_id]
            )
            np.testing.assert_allclose(
                shifted.env.physics.model.body_inertia[shifted_id],
                2 * base.env.physics.model.body_inertia[base_id],
            )
        np.testing.assert_allclose(
            shifted.env.physics.model.dof_damping, 3 * base.env.physics.model.dof_damping
        )
    finally:
        base.close()
        shifted.close()


@pytest.mark.parametrize("env_cls", [DMCCartpoleAgentEnv, DMCBallInCupAgentEnv])
def test_new_task_dynamics_shift_scales_dynamic_bodies(env_cls) -> None:
    base = env_cls(render_size=16)
    shifted = env_cls(
        render_size=16,
        density_scale=2.0,
        damping_scale=3.0,
    )
    try:
        dynamic_bodies = np.flatnonzero(base.env.physics.model.body_mass > 0)
        np.testing.assert_allclose(
            shifted.env.physics.model.body_mass[dynamic_bodies],
            2 * base.env.physics.model.body_mass[dynamic_bodies],
        )
        np.testing.assert_allclose(
            shifted.env.physics.model.body_inertia[dynamic_bodies],
            2 * base.env.physics.model.body_inertia[dynamic_bodies],
        )
        np.testing.assert_allclose(
            shifted.env.physics.model.dof_damping, 3 * base.env.physics.model.dof_damping
        )
    finally:
        base.close()
        shifted.close()


def _gl_available() -> bool:
    if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
        return False
    try:
        env = DMCReacherAgentEnv(render_size=16)
        state = env.sample_random_start_state(seed=0)
        env.reset(seed=0, state=state)
        env.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
def test_collector_keeps_float64_replay_master(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    output = tmp_path / "collection"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jepa_agent.data.envs.dmc.collect",
            "--env",
            "dmc_reacher_hard",
            "--output",
            str(output),
            "--episodes",
            "2",
            "--steps",
            "3",
            "--image-size",
            "16",
            "--workers",
            "1",
        ],
        check=True,
        env=os.environ,
    )

    from jepa_agent.data.lerobot import LeRobotV3Reader

    reader = LeRobotV3Reader(output / "train")
    states = reader.column("observation.state")
    manifest = reader.sidecar["source_manifest"]
    assert states.dtype == torch.float64
    assert not torch.equal(states, states.float().double())
    assert manifest["states"] == {"shape": [4], "dtype": "float64"}


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
def test_reset_step_and_registry_render_hwc_uint8() -> None:
    env = make_env("dmc_reacher_hard", render_size=32, action_repeat=2)
    assert isinstance(env, DMCReacherAgentEnv)
    try:
        init = env.sample_random_start_state(seed=3)
        goal = env.sample_random_goal_state(seed=3, start_state=init)
        obs, restored = env.reset(seed=3, state=init)
        np.testing.assert_allclose(restored, init)
        assert obs["visual"].shape == (32, 32, 3)
        assert obs["visual"].dtype == np.uint8
        assert obs["visual"].std() > 1
        assert obs["proprio"].shape == (4,)

        step_obs, states = env.step(np.zeros((2, 2), dtype=np.float32))
        assert step_obs["visual"].shape == (2, 32, 32, 3)
        assert states.shape == (2, 4)
        assert isinstance(env.evaluate(states[-1], goal).success, bool)
    finally:
        env.close()


def test_floor_texture_roll_follows_plane_axes() -> None:
    """Unequal sizes and repeats shift rows along Y and columns along X."""
    texture = np.arange(8 * 12 * 3).reshape(8, 12, 3)
    original = texture.copy()
    # X: 12/2 - .5*12*1/2 = 3; Y: 8/2 - .25*8*3/2 = 1.
    rolled = _roll_floor_texture(texture, np.array([0.5, 0.25]), np.array([1.0, 3.0]))
    rows, cols = np.indices((8, 12))
    np.testing.assert_array_equal(rolled, original[(rows - 1) % 8, (cols - 3) % 12])
    np.testing.assert_array_equal(texture, original)
    with pytest.raises(RuntimeError, match="not a whole texel"):
        _roll_floor_texture(texture, np.array([0.3, 0.25]), np.array([1.0, 3.0]))


def test_invalid_floor_texture_anchor() -> None:
    with pytest.raises(ValueError, match="floor_texture_anchor"):
        DMCReacherAgentEnv(floor_texture_anchor="middle")


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
def test_center_floor_anchor_puts_the_checker_corner_in_the_middle() -> None:
    """The four floor quadrants alternate, where the corner anchor paints them alike."""
    state = np.array([0.3, 1.0, 0.0, 0.0])
    patches = [(slice(r - 2, r + 3), slice(c - 2, c + 3)) for r in (20, 108) for c in (20, 108)]

    def quadrants(anchor: str) -> np.ndarray:
        env = DMCReacherAgentEnv(render_size=128, action_repeat=1, floor_texture_anchor=anchor)
        try:
            obs, _ = env.reset(seed=0, state=state)
            return np.array([obs["visual"][patch].mean() for patch in patches])
        finally:
            env.close()

    top_left, top_right, bottom_left, bottom_right = quadrants("center")
    gap = abs(top_left - top_right)
    assert gap > 5  # neighbouring quadrants are different checker cells
    assert abs(top_left - bottom_right) < gap / 2  # diagonal quadrants match
    assert abs(top_right - bottom_left) < gap / 2
    assert np.ptp(quadrants("corner")) < gap / 2


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
def test_corner_floor_anchor_draws_one_checker_cell() -> None:
    """Four floor quadrants match the native dark cell across fixed-pose resets."""
    state = np.array([0.3, 1.0, 0.0, 0.0])
    # Floor samples away from the arm; local patches avoid relying on one pixel.
    patches = [(slice(r - 2, r + 3), slice(c - 2, c + 3)) for r in (20, 108) for c in (20, 108)]
    native = DMCReacherAgentEnv(render_size=128, action_repeat=1)
    corner = DMCReacherAgentEnv(render_size=128, action_repeat=1, floor_texture_anchor="corner")
    light_env = None
    try:
        obs, _ = native.reset(seed=0, state=state)
        samples = np.array([obs["visual"][patch].mean(axis=(0, 1)) for patch in patches])
        dark = samples[samples.mean(axis=1).argmin()]
        if not _mujoco_anchors_at_corner():
            light = samples[samples.mean(axis=1).argmax()]
        else:
            # Native is already uniformly dark. Shift its checker by half a
            # texture in X to obtain a light-cell reference before GL upload.
            light_env = DMCReacherAgentEnv(render_size=128, action_repeat=1)
            texels, _, _ = _floor_texels(light_env.env.physics.model)
            texels[:] = np.roll(texels, texels.shape[1] // 2, axis=1)
            obs, _ = light_env.reset(seed=0, state=state)
            light = np.array([obs["visual"][patch].mean(axis=(0, 1)) for patch in patches]).mean(
                axis=0
            )
        assert (light - dark).mean() > 20
        for seed in (0, 1, 2):
            obs, _ = corner.reset(seed=seed, state=state)
            pixels = np.concatenate([obs["visual"][patch].reshape(-1, 3) for patch in patches])
            assert np.abs(pixels.astype(float) - dark).max() < 15
            assert (light - pixels).mean(axis=1).min() > 15
    finally:
        native.close()
        corner.close()
        if light_env is not None:
            light_env.close()


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
def test_hidden_native_target_cannot_change_visual_goal() -> None:
    env = DMCReacherAgentEnv(render_size=32, hide_target=True)
    try:
        state = np.array([0.7, -1.1, 0.0, 0.0])
        obs_a, _ = env.reset(seed=1, state=state)
        target_a = env.env.physics.model.geom_pos[env._target_geom_id].copy()
        obs_b, _ = env.reset(seed=2, state=state)
        target_b = env.env.physics.model.geom_pos[env._target_geom_id].copy()
        # Different seeds place the native target differently, but with the
        # target hidden the same arm pose must define the exact same pixels.
        assert not np.array_equal(target_a, target_b)
        np.testing.assert_array_equal(obs_a["visual"], obs_b["visual"])
    finally:
        env.close()


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
@pytest.mark.parametrize(
    ("env_name", "env_cls", "state_dim", "action_dim"),
    [
        ("dmc_cartpole_swingup", DMCCartpoleAgentEnv, 4, 1),
        ("dmc_ball_in_cup_catch", DMCBallInCupAgentEnv, 8, 2),
    ],
)
def test_new_tasks_reset_step_and_registry(env_name, env_cls, state_dim, action_dim) -> None:
    env = make_env(env_name, render_size=32, action_repeat=2)
    assert isinstance(env, env_cls)
    try:
        init = env.sample_random_start_state(seed=3)
        goal = env.sample_random_goal_state(seed=3, start_state=init)
        obs, restored = env.reset(seed=3, state=init)
        np.testing.assert_allclose(restored, init)
        assert obs["visual"].shape == (32, 32, 3)
        assert obs["visual"].dtype == np.uint8
        assert obs["visual"].std() > 1
        assert obs["proprio"].shape == (state_dim,)

        step_obs, states = env.step(np.zeros((2, action_dim), dtype=np.float32))
        assert step_obs["visual"].shape == (2, 32, 32, 3)
        assert states.shape == (2, state_dim)
        assert isinstance(env.evaluate(states[-1], goal).success, bool)
    finally:
        env.close()


@pytest.mark.skipif(not _gl_available(), reason="no GL backend (use MUJOCO_GL=osmesa/egl)")
@pytest.mark.parametrize(
    ("env_cls", "actions"),
    [
        (
            DMCReacherAgentEnv,
            np.array([[0.2, -0.4], [-0.1, 0.5], [0.0, 0.0]], dtype=np.float32),
        ),
        (DMCCartpoleAgentEnv, np.array([[0.2], [-0.1], [0.0]], dtype=np.float32)),
        (
            DMCBallInCupAgentEnv,
            np.array([[0.2, -0.4], [-0.1, 0.5], [0.0, 0.0]], dtype=np.float32),
        ),
    ],
)
def test_float64_midtrajectory_state_replays_original_suffix(env_cls, actions) -> None:
    source = env_cls(render_size=32, action_repeat=2)
    replay = env_cls(render_size=32, action_repeat=2)
    try:
        init = source.sample_random_start_state(seed=42)
        source.reset(seed=42, state=init)
        _obs, prefix_states = source.step(actions[:1])
        stored_midpoint = prefix_states[-1]
        expected_obs, expected_states = source.step(actions[1:])

        replay.reset(seed=42, state=stored_midpoint)
        replay_obs, replay_states = replay.step(actions[1:])
        assert stored_midpoint.dtype == np.float64
        for key, expected in expected_obs.items():
            np.testing.assert_array_equal(expected, replay_obs[key])
        np.testing.assert_array_equal(expected_states, replay_states)
    finally:
        source.close()
        replay.close()

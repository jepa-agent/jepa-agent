"""Newton rope env: pure state-layer tests plus sim-backed GPU-tier checks.

The state layout, the Chamfer success criterion, the goal transform and the
action sampler are simulator-free (numpy only), so those suites run everywhere —
including in CI, which has neither Newton nor a GPU. The sim-backed tests need
the ``envs-rope`` extra AND a CUDA device; they are marked ``gpu`` (excluded by
default) and skip when the simulator cannot be built.
"""

import numpy as np
import pytest

from jepa_agent.envs.rope import state as rs
from jepa_agent.envs.rope.config import (
    START_CLEARANCE,
    WORKSPACE_X,
    WORKSPACE_Y,
    RopeSceneConfig,
)
from jepa_agent.envs.rope.wrapper import RopeAgentEnv


def straight_rope(n=20, y=0.0, z=0.008, x0=0.37, x1=0.69):
    """A straight resting rope as a state vector, identity orientations."""
    poses = np.zeros((n, rs.STATE_STRIDE), dtype=np.float32)
    poses[:, 0] = np.linspace(x0, x1, n)
    poses[:, 1] = y
    poses[:, 2] = z
    poses[:, 6] = 1.0
    return rs.pack(poses)


class TestStateLayout:
    def test_pack_unpack_roundtrip(self):
        poses = rs.unpack(straight_rope())
        np.testing.assert_array_equal(rs.unpack(rs.pack(poses)), poses)

    def test_positions_are_the_first_three_entries(self):
        poses = rs.unpack(straight_rope())
        np.testing.assert_array_equal(rs.positions(rs.pack(poses)), poses[:, :3])

    def test_ragged_state_is_rejected(self):
        with pytest.raises(ValueError, match="not a multiple"):
            rs.unpack(np.zeros(13))


class TestSuccessCriterion:
    """The criterion is a science constant; see docs/envs/rope.md."""

    def test_identical_ropes_score_zero_and_succeed(self):
        state = straight_rope()
        result = RopeAgentEnv().evaluate(state, state)
        assert result.success
        assert result.metrics["chamfer_distance"] == 0.0

    def test_threshold_boundary(self):
        env = RopeAgentEnv()
        state = straight_rope()
        # A pure translation of d moves every nearest-neighbour pair by ~d along
        # the rope's interior, so Chamfer ~ 2d; step either side of the threshold.
        inside = rs.transform_state(state, 0.0, (0.4 * rs.SUCCESS_CHAMFER_M, 0.0))
        outside = rs.transform_state(state, 0.0, (4.0 * rs.SUCCESS_CHAMFER_M, 0.0))
        assert env.evaluate(state, inside).success
        assert not env.evaluate(state, outside).success

    def test_chamfer_is_symmetric(self):
        a = rs.positions(straight_rope())
        b = rs.positions(rs.transform_state(straight_rope(), 0.3, (0.05, -0.02)))
        assert rs.chamfer_distance(a, b) == pytest.approx(rs.chamfer_distance(b, a))

    def test_evaluate_needs_a_goal(self):
        with pytest.raises(TypeError, match="judges a goal state"):
            RopeAgentEnv().evaluate(straight_rope(), None)

    def test_evaluate_needs_no_simulator(self):
        """The whole point of keeping the metric pure: it never builds a scene."""
        env = RopeAgentEnv()
        env.evaluate(straight_rope(), straight_rope())
        assert env._scene is None


class TestGoalTransform:
    def test_rigid_motion_preserves_pairwise_distances(self):
        state = straight_rope()
        moved = rs.transform_state(state, 0.7, (0.05, -0.03))
        before = np.linalg.norm(np.diff(rs.positions(state), axis=0), axis=1)
        after = np.linalg.norm(np.diff(rs.positions(moved), axis=0), axis=1)
        np.testing.assert_allclose(before, after, atol=1e-6)

    def test_rotation_is_about_the_centroid(self):
        state = straight_rope()
        centroid = rs.positions(state)[:, :2].mean(axis=0)
        rotated = rs.transform_state(state, 1.1, (0.0, 0.0))
        np.testing.assert_allclose(rs.positions(rotated)[:, :2].mean(axis=0), centroid, atol=1e-6)

    def test_quaternions_stay_normalized(self):
        rotated = rs.transform_state(straight_rope(), 2.0, (0.1, 0.1))
        norms = np.linalg.norm(rs.unpack(rotated)[:, 3:], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_height_is_untouched(self):
        state = straight_rope()
        moved = rs.transform_state(state, 1.4, (0.07, 0.02))
        np.testing.assert_allclose(rs.positions(moved)[:, 2], rs.positions(state)[:, 2], atol=1e-7)


class TestActionSampling:
    """Ported from DINO-WM's ``sample_deform_actions``; see docs/envs/rope.md."""

    def test_endpoints_stay_in_the_workspace(self):
        rng = np.random.default_rng(0)
        state = straight_rope()
        actions = np.stack([rs.sample_push_action(rng, state) for _ in range(200)])
        assert (actions[:, [0, 2]] >= WORKSPACE_X[0]).all()
        assert (actions[:, [0, 2]] <= WORKSPACE_X[1]).all()
        assert (actions[:, [1, 3]] >= WORKSPACE_Y[0]).all()
        assert (actions[:, [1, 3]] <= WORKSPACE_Y[1]).all()

    def test_start_clears_the_rope(self):
        rng = np.random.default_rng(1)
        state = straight_rope()
        cloud = rs.positions(state)[:, :2]
        for _ in range(200):
            start = rs.sample_push_action(rng, state)[:2]
            assert np.linalg.norm(cloud - start, axis=1).min() > START_CLEARANCE

    def test_sweeps_pass_through_the_rope(self):
        """The reason the sampler is not uniform: a uniform sweep misses the rope."""
        rng = np.random.default_rng(2)
        state = straight_rope()
        cloud = rs.positions(state)[:, :2]
        for _ in range(200):
            action = rs.sample_push_action(rng, state)
            begin, end = action[:2], action[2:]
            span = end - begin
            t = np.clip((cloud - begin) @ span / (span @ span), 0.0, 1.0)
            closest = np.linalg.norm(begin + t[:, None] * span - cloud, axis=1).min()
            assert closest < START_CLEARANCE

    def test_is_reproducible_from_a_seed(self):
        state = straight_rope()
        first = rs.sample_push_action(np.random.default_rng(5), state)
        second = rs.sample_push_action(np.random.default_rng(5), state)
        np.testing.assert_array_equal(first, second)

    def test_sweep_carries_through_rather_than_stopping_at_the_rope(self):
        """``PUSH_OVERSHOOT`` exists so the tool passes through the rope.

        Checked as a property of the sweep rather than of its endpoint: the
        endpoint's distance to the *nearest* segment is not the overshoot, since a
        sweep angled along the rope ends up beside a different segment than the one
        it aimed at. What must hold is that closest approach happens well before
        the sweep ends — a sweep that stopped at the rope would barely move it.
        """
        rng = np.random.default_rng(3)
        state = straight_rope()
        cloud = rs.positions(state)[:, :2]
        for _ in range(200):
            action = rs.sample_push_action(rng, state)
            begin, span = action[:2], action[2:] - action[:2]
            t = np.clip((cloud - begin) @ span / (span @ span), 0.0, 1.0)
            nearest = int(np.argmin(np.linalg.norm(begin + t[:, None] * span - cloud, axis=1)))
            assert t[nearest] < 0.9


class TestConstruction:
    def test_rope_fits_inside_the_workspace(self):
        """Both spans must exceed the rope, or it cannot be placed at any yaw."""
        length = RopeSceneConfig().rope_length
        assert WORKSPACE_X[1] - WORKSPACE_X[0] > length
        assert WORKSPACE_Y[1] - WORKSPACE_Y[0] > length

    def test_unknown_knob_is_rejected_eagerly(self):
        with pytest.raises(TypeError):
            RopeAgentEnv(no_such_knob=1.0)

    def test_action_bounds_match_the_workspace(self):
        env = RopeAgentEnv()
        np.testing.assert_allclose(
            env.action_low, [WORKSPACE_X[0], WORKSPACE_Y[0], WORKSPACE_X[0], WORKSPACE_Y[0]]
        )
        np.testing.assert_allclose(
            env.action_high, [WORKSPACE_X[1], WORKSPACE_Y[1], WORKSPACE_X[1], WORKSPACE_Y[1]]
        )

    def test_wrong_action_shape_is_rejected(self):
        env = RopeAgentEnv()
        with pytest.raises(ValueError, match=r"actions \(T, 4\)"):
            env.step(np.zeros((3, 2), dtype=np.float32))
        assert env._scene is None  # rejected before the sim was ever needed

    def test_satisfies_the_agentenv_contract(self):
        from jepa_agent.envs.core import AgentEnv

        assert isinstance(RopeAgentEnv(), AgentEnv)

    def test_registered(self):
        from jepa_agent.envs.registration import make_env

        assert isinstance(make_env("rope"), RopeAgentEnv)


# --- sim-backed: needs the envs-rope extra and a CUDA device ----------------


@pytest.fixture(scope="module")
def rope_env():
    env = RopeAgentEnv()
    try:
        env.sample_random_start_state(0)
    except Exception as exc:  # no Newton, no CUDA, or no asset cache on this node
        pytest.skip(f"Newton rope sim unavailable: {exc}")
    yield env
    env.close()


@pytest.mark.gpu
@pytest.mark.env
def test_start_state_is_a_resting_rope_in_the_workspace(rope_env):
    state = rope_env.sample_random_start_state(0)
    cloud = rs.positions(state)
    assert state.shape == (rope_env.scene_config.rope_segments * rs.STATE_STRIDE,)
    assert np.isfinite(state).all()
    assert (cloud[:, 0] >= WORKSPACE_X[0] - 0.02).all() and (
        cloud[:, 0] <= WORKSPACE_X[1] + 0.02
    ).all()
    assert (cloud[:, 1] >= WORKSPACE_Y[0] - 0.02).all() and (
        cloud[:, 1] <= WORKSPACE_Y[1] + 0.02
    ).all()
    # Resting on the table, at roughly one rope radius above it.
    np.testing.assert_allclose(cloud[:, 2], rope_env.scene_config.rope_radius, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.env
def test_reset_restores_the_state_exactly(rope_env):
    """Restore must be exact: the scene reset writes the poses and clears the
    solvers' cached previous step (docs/envs/rope.md)."""
    start = rope_env.sample_random_start_state(1)
    _, first = rope_env.reset(1, start)
    np.testing.assert_array_equal(first, start)
    rope_env.step(rs.sample_push_action(np.random.default_rng(0), start)[None])
    _, second = rope_env.reset(1, start)
    np.testing.assert_array_equal(second, start)


@pytest.mark.gpu
@pytest.mark.env
def test_step_shapes_and_a_push_moves_the_rope(rope_env):
    start = rope_env.sample_random_start_state(2)
    goal = rope_env.sample_random_goal_state(2, start)
    obs, state = rope_env.reset(2, start)
    assert obs["visual"].shape == (224, 224, 3) and obs["visual"].dtype == np.uint8
    assert obs["proprio"].shape == (1,)

    actions = np.stack([rs.sample_push_action(np.random.default_rng(4), state)])
    obses, states = rope_env.step(actions)
    assert obses["visual"].shape == (1, 224, 224, 3)
    assert states.shape == (1, start.shape[0])
    assert np.isfinite(states).all()
    # The sampler aims through the rope, so a push must actually move it.
    assert rs.chamfer_distance(rs.positions(states[-1]), rs.positions(start)) > 1e-3
    # And must leave it lying on the table, not launched.
    assert rs.positions(states[-1])[:, 2].max() < 0.05
    assert isinstance(rope_env.evaluate(states[-1], goal).success, bool)


@pytest.mark.gpu
@pytest.mark.env
def test_goal_state_stays_in_the_workspace(rope_env):
    start = rope_env.sample_random_start_state(5)
    for seed in range(8):
        cloud = rs.positions(rope_env.sample_random_goal_state(seed, start))
        assert (cloud[:, 0] >= WORKSPACE_X[0] - 1e-6).all()
        assert (cloud[:, 0] <= WORKSPACE_X[1] + 1e-6).all()
        assert (cloud[:, 1] >= WORKSPACE_Y[0] - 1e-6).all()
        assert (cloud[:, 1] <= WORKSPACE_Y[1] + 1e-6).all()

"""Newton rope env: pure state-layer tests plus sim-backed GPU-tier checks.

The state layout, the Chamfer success criterion, the goal transform and the
action sampler are simulator-free (numpy only), so those suites run everywhere —
including in CI, which has neither Newton nor a GPU. The sim-backed tests need
the ``envs-isaaclab`` extra AND a CUDA device; they are marked ``gpu`` (excluded by
default) and skip when the simulator cannot be built.
"""

from typing import Any

import numpy as np
import pytest

from jepa_agent.envs.isaaclab.config import CONTACT_GAP, WORKSPACE_X, WORKSPACE_Y
from jepa_agent.envs.isaaclab.rope import state as rs
from jepa_agent.envs.isaaclab.rope.config import (
    ROPE_PLACEMENT_MARGIN,
    START_CLEARANCE,
    RopeSceneConfig,
)
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv


def straight_rope(n=20, y=0.0, z=0.008, x0=0.40, x1=0.66):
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

    def test_goals_differ_from_the_start_and_vary_by_seed(self):
        """A goal equal to the start, or constant across seeds, is a silent no-op."""
        env = RopeAgentEnv()
        start = straight_rope()
        goals = [env.sample_random_goal_state(seed, start) for seed in range(6)]
        for goal in goals:
            assert rs.chamfer_distance(rs.positions(goal), rs.positions(start)) > 1e-3
        assert not any(np.array_equal(goals[0], other) for other in goals[1:])

    def test_height_is_untouched(self):
        state = straight_rope()
        moved = rs.transform_state(state, 1.4, (0.07, 0.02))
        np.testing.assert_allclose(rs.positions(moved)[:, 2], rs.positions(state)[:, 2], atol=1e-7)


class TestActionSampling:
    """The sampler is aimed through the rope; see docs/envs/rope.md."""

    @pytest.mark.parametrize(
        ("y", "label"),
        [(0.0, "centred"), (0.32, "at the boundary"), (0.45, "pushed outside the box")],
    )
    def test_endpoints_stay_in_the_workspace(self, y, label):
        """Including when the rope has been pushed out of reach.

        Random pushes ratchet the rope outwards, and once no valid start clears it
        the sampler takes its degenerate fallback. That fallback swept through the
        rope's raw centroid, so for an escaped rope it returned an out-of-bounds
        action that the wrapper then silently clamped into a different push. A
        centred rope never reaches that branch, which is why it went unnoticed.
        """
        rng = np.random.default_rng(0)
        state = straight_rope(y=y)
        actions = np.stack([rs.sample_push_action(rng, state) for _ in range(200)])
        assert (actions[:, [0, 2]] >= WORKSPACE_X[0]).all(), label
        assert (actions[:, [0, 2]] <= WORKSPACE_X[1]).all(), label
        assert (actions[:, [1, 3]] >= WORKSPACE_Y[0]).all(), label
        assert (actions[:, [1, 3]] <= WORKSPACE_Y[1]).all(), label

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
    def test_observation_uses_the_approved_scene_framing(self):
        cfg = RopeSceneConfig()
        assert cfg.camera_eye == cfg.scene_camera_eye
        assert cfg.camera_target == cfg.scene_camera_target
        assert cfg.camera_fov == cfg.scene_camera_fov

    @pytest.mark.parametrize(
        "overrides",
        [
            {"camera_eye": (1.0, -0.4, 0.9)},
            {"camera_target": (0.5, 0.0, -0.1)},
            {"camera_fov": 60.0},
        ],
    )
    def test_camera_overrides_carry_to_default_scene_view(self, overrides):
        cfg = RopeSceneConfig(**overrides)
        assert cfg.scene_camera_eye == cfg.camera_eye
        assert cfg.scene_camera_target == cfg.camera_target
        assert cfg.scene_camera_fov == cfg.camera_fov

    def test_explicit_scene_camera_overrides_are_preserved(self):
        cfg = RopeSceneConfig(
            camera_eye=(1.0, 0.0, 0.9),
            scene_camera_eye=(0.95, -0.5, 0.85),
            camera_target=(0.5, 0.0, 0.0),
            scene_camera_target=(0.52, -0.04, -0.25),
            camera_fov=60.0,
            scene_camera_fov=56.0,
        )
        assert cfg.scene_camera_eye == (0.95, -0.5, 0.85)
        assert cfg.scene_camera_target == (0.52, -0.04, -0.25)
        assert cfg.scene_camera_fov == 56.0

    @pytest.mark.parametrize("view", ["obs", "scene"])
    def test_close_cameras_keep_the_table_in_frame(self, view):
        cfg = RopeSceneConfig()
        prefix = "" if view == "obs" else "scene_"
        eye = np.asarray(getattr(cfg, prefix + "camera_eye"))
        target = np.asarray(getattr(cfg, prefix + "camera_target"))
        distance = np.linalg.norm(target - eye)
        assert distance < 1.35
        forward = (target - eye) / distance
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        centre, half = np.asarray(cfg.table_center), 0.5 * np.asarray(cfg.table_size)
        corners = np.array(
            [
                [centre[0] + sx * half[0], centre[1] + sy * half[1], z]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for z in (
                    (cfg.table_height,)
                    if view == "obs"
                    else (cfg.table_height, cfg.table_height - cfg.table_floor_depth)
                )
            ]
        )
        delta = corners - eye
        depth = delta @ forward
        assert (depth > 0).all()
        tangent = np.tan(0.5 * np.deg2rad(getattr(cfg, prefix + "camera_fov")))
        pixels = 0.5 + np.stack([delta @ right, -(delta @ up)], axis=-1) / (
            2 * depth[:, None] * tangent
        )
        assert (pixels >= 0.06).all() and (pixels <= 0.94).all()
        assert np.ptp(pixels, axis=0).max() > 0.65

    def test_resized_table_drives_action_and_spawn_bounds(self):
        env = RopeAgentEnv(table_center=(0.51, 0.03), table_size=(0.48, 0.62))
        cfg = env.scene_config
        np.testing.assert_allclose(cfg.workspace_x, (0.32, 0.70))
        np.testing.assert_allclose(cfg.workspace_y, (-0.23, 0.29))
        np.testing.assert_allclose(env.action_low, (0.32, -0.23, 0.32, -0.23))
        np.testing.assert_allclose(env.action_high, (0.70, 0.29, 0.70, 0.29))
        half_segment = 0.5 * cfg.rope_length / cfg.rope_segments
        base = rs.transform_state(
            straight_rope(n=12, x0=0.4 + half_segment, x1=0.66 - half_segment),
            0.7,
            (0.0, 0.0),
        )
        for seed in range(100):
            placed = rs.random_start_placement(seed, base, cfg.rope_length, config=cfg)
            cloud = rs.positions(placed)[:, :2]
            lo = np.array([cfg.workspace_x[0], cfg.workspace_y[0]])
            hi = np.array([cfg.workspace_x[1], cfg.workspace_y[1]])
            assert (cloud.min(axis=0) - cfg.rope_radius >= lo).all()
            assert (cloud.max(axis=0) + cfg.rope_radius <= hi).all()
            action = env.sample_random_action(seed, placed).reshape(2, 2)
            assert (action >= lo - 1e-7).all() and (action <= hi + 1e-7).all()
            goal = rs.positions(env.sample_random_goal_state(seed, placed))[:, :2]
            assert (goal.min(axis=0) - cfg.rope_radius >= lo).all()
            assert (goal.max(axis=0) + cfg.rope_radius <= hi).all()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"table_size": (-0.5, 0.78)},
            {"table_size": (0.3, 0.78)},
            {"table_center": (float("nan"), 0.0)},
            {"table_thickness": 0.0},
            {"light_direction": (0.0, 0.0, 0.0)},
        ],
    )
    def test_invalid_table_or_light_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            RopeAgentEnv(**kwargs)

    def test_oversized_placement_is_rejected_instead_of_leaving_table(self):
        with pytest.raises(ValueError, match="fit"):
            rs.placement_bounds(np.array([1.0, 1.0]))

    def test_rope_fits_with_approach_room_on_every_side(self):
        """Both spans must exceed the rope plus a margin at each end, or a rope at
        that yaw can only ever be approached from one side."""
        length = RopeSceneConfig().rope_length
        needed = length + 2 * ROPE_PLACEMENT_MARGIN
        assert WORKSPACE_X[1] - WORKSPACE_X[0] > needed
        assert WORKSPACE_Y[1] - WORKSPACE_Y[0] > needed

    def test_chain_capsules_overlap(self):
        """Abutting capsules render as a string of beads rather than a rope."""
        cfg = RopeSceneConfig()
        half_segment = 0.5 * cfg.rope_length / cfg.rope_segments
        half_height = half_segment - (1.0 - cfg.chain_capsule_overlap) * cfg.rope_radius
        assert half_height > 0.0, "capsule degenerates to a sphere"
        assert 2 * (half_height + cfg.rope_radius) > 2 * half_segment, "capsules do not overlap"

    def test_unknown_knob_is_rejected_eagerly(self):
        with pytest.raises(TypeError):
            RopeAgentEnv(no_such_knob=1.0)

    def test_travel_speed_is_off_by_default(self):
        """Equal speeds mean the distance gate changes nothing: the shipped env
        still resolves every frame of a push at ``eef_speed``."""
        cfg = RopeSceneConfig()
        assert cfg.travel_speed == cfg.eef_speed

    def test_contact_gate_must_absorb_a_whole_fast_step(self):
        """A gate the tool can clear in one fast step lets it jump straight into
        contact without any frame resolved at ``eef_speed`` — which is how a fast
        travel drove the sim non-finite."""
        cfg = RopeSceneConfig()
        one_step = 2.0 * cfg.frame_dt
        with pytest.raises(ValueError, match="contact_gate"):
            RopeAgentEnv(travel_speed=2.0, contact_gate=one_step)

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
        # The registry imports gymnasium at module level; the rest of this file
        # deliberately needs no extra, so guard only this test rather than skipping
        # the whole module on a bare install.
        pytest.importorskip("gymnasium")
        from jepa_agent.envs.registration import make_env

        assert isinstance(make_env("isaaclab_rope"), RopeAgentEnv)


# --- sim-backed: needs the envs-isaaclab extra and a CUDA device ----------------


@pytest.fixture
def rope_env(rope_sim):
    env = RopeAgentEnv()
    env.sample_random_start_state(0)
    yield env
    env.close()


@pytest.mark.gpu
@pytest.mark.env
def test_start_state_is_a_resting_rope_in_the_workspace(rope_env):
    state = rope_env.sample_random_start_state(0)
    cloud = rs.positions(state)
    assert state.shape == (rope_env.scene_config.rope_segments * rs.STATE_STRIDE,)
    assert len(rope_env.scene.object_bodies) == rope_env.scene_config.rope_segments
    assert np.isfinite(state).all()
    assert (cloud[:, 0] >= WORKSPACE_X[0] - 0.02).all() and (
        cloud[:, 0] <= WORKSPACE_X[1] + 0.02
    ).all()
    assert (cloud[:, 1] >= WORKSPACE_Y[0] - 0.02).all() and (
        cloud[:, 1] <= WORKSPACE_Y[1] + 0.02
    ).all()
    # Resting on the table. Segment frames sit one radius above the contact
    # surface, and contacts engage at CONTACT_GAP, so that is the rest height —
    # not the radius alone, which this test previously asserted and which passed
    # only because the discrepancy was exactly its tolerance.
    rest_height = rope_env.scene_config.rope_radius + CONTACT_GAP
    np.testing.assert_allclose(cloud[:, 2], rest_height, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.env
def test_chain_is_planar_and_low_dof(rope_env):
    """The chain is 14 DOF and strictly in-plane; the cable is neither.

    Pinned because the DOF count is a deliberate modelling choice, not an
    incidental one: a free root plus ball joints would silently restore the 39-DOF
    model, along with the out-of-plane folding it allowed.
    """
    import newton

    scene = rope_env.scene
    dof_start = scene.model.joint_qd_start.numpy()
    dofs = sum(int(dof_start[j + 1] - dof_start[j]) for j in scene.object_joints)
    kinds = {int(scene.model.joint_type.numpy()[j]) for j in scene.object_joints}

    assert dofs == 14
    assert kinds == {int(newton.JointType.D6), int(newton.JointType.REVOLUTE)}


@pytest.mark.gpu
@pytest.mark.env
@pytest.mark.parametrize("yaw_deg", [0.0, 45.0, -30.0])
def test_build_pose_honours_rope_center_and_yaw(rope_env, yaw_deg):
    """Both models must build where the config says, at the angle it says.

    The chain ignored both: an articulated body's pose comes from forward
    kinematics over the joint coordinates, not from the xform passed to
    ``add_link``, so with the root's coords left at zero the whole rope was built
    at the joint frame along world +X — at the robot's base, not at
    ``rope_center``. It went unnoticed because ``sample_random_start_state``
    rigidly re-places the rope afterwards and hid it.
    """
    cfg = rope_env.scene_config
    rope_env.close()
    env = RopeAgentEnv(rope_yaw=np.radians(yaw_deg))
    try:
        env.scene.reset(None)
        cloud = rs.positions(env.scene.rope_state())
    finally:
        env.close()

    np.testing.assert_allclose(cloud[:, :2].mean(axis=0), cfg.rope_center, atol=2e-3)
    span = cloud[-1] - cloud[0]
    assert np.degrees(np.arctan2(span[1], span[0])) == pytest.approx(yaw_deg, abs=1.0)
    spacing = np.linalg.norm(np.diff(cloud, axis=0), axis=1)
    np.testing.assert_allclose(spacing, cfg.rope_length / cfg.rope_segments, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.env
def test_build_pose_survives_a_push(rope_env):
    """``reset(None)`` must restore the build pose, not whatever a push left.

    ``eval_fk`` re-poses the chains from their joint coordinates but does not
    touch ROD bodies -- Newton advances those directly in ``SolverVBD`` -- and the
    ``flags=0`` reset deliberately skips the BODY_Q copy that would. So the cable
    used to sit wherever the last push left it, and ``sample_random_start_state``
    then rigidly transformed a bent rope as if it were the straight build pose.
    Only a fresh env was ever checked, which is why nothing caught it.
    """
    scene = rope_env.scene
    scene.reset(None)
    build = scene.rope_state().copy()

    start = rope_env.sample_random_start_state(3)
    rope_env.reset(3, start)
    rope_env.step(rs.sample_push_action(np.random.default_rng(7), start)[None])

    scene.reset(None)
    np.testing.assert_array_equal(scene.rope_state(), build)

    # ... and the start sampled afterwards is straight again.
    cloud = rs.positions(rope_env.sample_random_start_state(5))
    span = np.linalg.norm(cloud[0] - cloud[-1]) / rope_env.scene_config.rope_length
    cfg = rope_env.scene_config
    straight = (cfg.rope_segments - 1) * (cfg.rope_length / cfg.rope_segments) / cfg.rope_length
    assert span == pytest.approx(straight, abs=5e-3)


@pytest.mark.gpu
@pytest.mark.env
def test_rope_rests_at_the_contact_height(rope_env):
    """Both models build the rope where it would settle, so neither starts by
    fighting the table (the chain previously sat inside the contact gap)."""
    state = rope_env.sample_random_start_state(9)
    heights = rs.positions(state)[:, 2]
    np.testing.assert_allclose(heights, rope_env.scene.rest_height(), atol=1e-4)


@pytest.mark.gpu
@pytest.mark.env
def test_start_states_are_actually_randomized(rope_env):
    """Guards the failure mode that made the restore test below vacuous.

    ``solver.reset``'s default flags reset BODY_Q by *copying ``model.body_q``*,
    so a reset that passed them silently discarded the authored poses and every
    episode began at the straight build rope. Restoring "the start" was then
    trivially exact, because the start was the build pose too.
    """
    build = rope_env.scene.rope_state()  # the fixture leaves the scene at build pose
    first = rope_env.sample_random_start_state(1)
    second = rope_env.sample_random_start_state(2)
    assert rs.chamfer_distance(rs.positions(first), rs.positions(build)) > 1e-2
    assert rs.chamfer_distance(rs.positions(first), rs.positions(second)) > 1e-2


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
def test_reset_restores_a_never_simulated_state(rope_env):
    """The goal-image path: planning renders a goal by resetting to ``state_g``,
    which ``transform_state`` built and no simulator has ever produced."""
    start = rope_env.sample_random_start_state(4)
    goal = rope_env.sample_random_goal_state(4, start)
    obs, restored = rope_env.reset(4, goal)
    np.testing.assert_array_equal(restored, goal)
    assert obs["visual"].shape == (224, 224, 3)


@pytest.mark.gpu
@pytest.mark.env
def test_restore_leaves_no_residue(rope_env):
    """An intervening push must leave nothing behind in the solvers.

    Stated as a *difference* between two settles rather than an absolute drift
    bound, because the rope creeps slowly on its own (docs/envs/rope.md) and an
    absolute bound would be testing the creep rather than the restore. Without
    the history clear the rope left at 1.2 m on the frame after a restore, so
    the two settles would diverge enormously.

    Measured in Chamfer, not on the raw state vector: rod segments are round, so
    they twist freely about their own axis, and a quaternion difference can be
    large while the rope has not moved at all.
    """
    start = rope_env.sample_random_start_state(6)

    rope_env.reset(6, start)
    rope_env.scene.settle(20)
    undisturbed = rs.positions(rope_env.scene.rope_state())

    rope_env.step(rs.sample_push_action(np.random.default_rng(1), start)[None])
    rope_env.reset(6, start)
    rope_env.scene.settle(20)
    after_push = rs.positions(rope_env.scene.rope_state())

    residue = rs.chamfer_distance(undisturbed, after_push)
    assert residue < 1e-3, f"restore left {residue:.3e} m of residue from the push"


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


@pytest.mark.gpu
@pytest.mark.env
def test_arm_returns_home_after_every_push(rope_env):
    """The observation frame must be a function of the rope state alone.

    The action is a push primitive and the arm is its mechanism, not part of the
    episode state -- so the arm cannot be left parked wherever the last push
    ended. It used to be, ~0.18 m from home and pointing along the sweep, which
    put the previous action into the pixels of every frame.

    The tolerance is the controller's residual lag after ``settle_frames``, not a
    guess: the tip converges to ~0.3 mm, well under the ~6.7 mm that one pixel of
    the observation camera covers.
    """
    scene = rope_env.scene
    state = rope_env.sample_random_start_state(7)
    home_tip, home_quat = scene._home_tip.copy(), scene._home_quat.copy()
    for seed in range(3):
        _, states = rope_env.step(rope_env.sample_random_action(seed, state)[None])
        state = states[-1]
        assert np.abs(scene.tool_tip() - home_tip).max() < 1e-3
        assert np.abs(scene.tool_orientation() - home_quat).max() < 1e-3


def test_removed_solver_options_are_rejected():
    for option in ("rope_model", "admm_iterations", "xpbd_iterations", "vbd_iterations"):
        with pytest.raises(TypeError, match=option):
            kwargs: dict[str, Any] = {option: 1}
            RopeAgentEnv(**kwargs)


@pytest.mark.gpu
@pytest.mark.env
def test_scene_ownership_and_lazy_cameras(rope_env):
    scene = rope_env.scene
    assert scene._renderer is None
    other = RopeAgentEnv()
    with pytest.raises(RuntimeError, match="one live scene"):
        _ = other.scene
    image = scene.render("obs")
    assert image.shape == (1, 224, 224, 3)
    assert image.dtype == np.uint8
    assert image.std() > 1.0
    assert set(scene._cameras) == {"obs"}
    rope_env.close()
    assert other.scene is not scene
    other.close()


def test_negative_push_settle_duration_is_rejected():
    with pytest.raises(ValueError, match="settle_frames"):
        RopeAgentEnv(settle_frames=-1)


@pytest.mark.gpu
@pytest.mark.env
def test_finite_table_and_native_shadows(rope_env):
    import newton

    scene = rope_env.scene
    labels = list(scene.model.shape_label)
    table = next(i for i, name in enumerate(labels) if name == "table")
    floor = next(i for i, name in enumerate(labels) if name == "floor")
    assert scene.model.shape_type.numpy()[table] == int(newton.GeoType.BOX)
    assert scene.model.shape_type.numpy()[floor] == int(newton.GeoType.PLANE)
    np.testing.assert_allclose(
        scene.model.shape_scale.numpy()[table],
        [0.5 * x for x in (*scene.cfg.table_size, scene.cfg.table_thickness)],
    )
    scene.render("obs")
    scene._renderer.cfg.use_cuda_graph = False
    sensor = scene._renderer.newton_sensor
    with_shadows = scene.render("obs").copy()
    sensor.default_render_config.enable_shadows = False
    without_shadows = scene.render("obs").copy()
    sensor.default_render_config.enable_shadows = True
    restored = scene.render("obs")
    np.testing.assert_array_equal(with_shadows, restored)
    darker = without_shadows.astype(float).mean(axis=-1) - with_shadows.astype(float).mean(axis=-1)
    assert np.count_nonzero(darker > 20) > 200

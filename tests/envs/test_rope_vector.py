"""Batched rope env: N worlds in one Newton model.

The pure suite (shapes, validation, the criterion) runs everywhere. The
sim-backed suite is ``gpu``-marked and exists mainly to defend two properties
that would fail *silently*: that a world's physics does not depend on its
neighbours, and that batching did not change the task.
"""

import numpy as np
import pytest

from jepa_agent.envs.isaaclab.rope import state as rs
from jepa_agent.envs.isaaclab.rope.vector import RopeVectorAgentEnv
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv
from jepa_agent.envs.vector import VectorAgentEnv

# Allow millimetre-scale GPU contact variation while catching cross-world coupling.
NOISE_M = 0.005


def straight_rope(n=12):
    poses = np.zeros((n, rs.STATE_STRIDE), dtype=np.float32)
    poses[:, 0] = np.linspace(0.40, 0.66, n)
    poses[:, 2] = 0.01
    poses[:, 6] = 1.0
    return rs.pack(poses)


class TestConstruction:
    def test_satisfies_the_vector_contract(self):
        assert isinstance(RopeVectorAgentEnv(2), VectorAgentEnv)

    def test_num_envs_must_be_positive(self):
        with pytest.raises(ValueError, match="num_envs"):
            RopeVectorAgentEnv(0)

    def test_world_count_is_not_a_scene_override(self):
        """Two names for one quantity is how they drift apart."""
        with pytest.raises(TypeError, match="world_count"):
            RopeVectorAgentEnv(2, world_count=4)

    def test_world_count_follows_num_envs(self):
        assert RopeVectorAgentEnv(7).scene_config.world_count == 7

    def test_action_bounds_match_the_single_env(self):
        np.testing.assert_allclose(RopeVectorAgentEnv(3).action_low, RopeAgentEnv().action_low)
        np.testing.assert_allclose(RopeVectorAgentEnv(3).action_high, RopeAgentEnv().action_high)

    def test_unknown_knob_is_rejected_eagerly(self):
        with pytest.raises(TypeError):
            RopeVectorAgentEnv(2, no_such_knob=1.0)

    def test_per_episode_params_are_rejected(self):
        """This env has no per-episode knobs; accepting them silently would hide
        a whole sweep axis from whoever passed one."""
        env = RopeVectorAgentEnv(2)
        with pytest.raises(TypeError, match="no per-episode params"):
            env.sample_random_goal_state([0, 1], np.stack([straight_rope()] * 2), [{"a": 1}, {}])

    def test_wrong_action_shape_is_rejected(self):
        env = RopeVectorAgentEnv(3)
        with pytest.raises(ValueError, match=r"\(3, T, 4\)"):
            env.step(np.zeros((2, 5, 4), dtype=np.float32))
        assert env._scene is None  # rejected before the sim was ever needed

    def test_sub_env_refuses_rather_than_building_a_second_model(self):
        with pytest.raises(NotImplementedError, match="worlds inside one Newton model"):
            RopeVectorAgentEnv(2).sub_env(0)


class TestPureCriterion:
    def test_evaluate_matches_the_single_env(self):
        """Batching must not touch the task's definition."""
        env, single = RopeVectorAgentEnv(2), RopeAgentEnv()
        start = straight_rope()
        goal = rs.transform_state(start, 0.0, (0.10, 0.0))
        states = np.stack([start, goal])
        tasks = [goal, goal]

        out = env.evaluate(states, tasks)
        assert out["success"].tolist() == [
            single.evaluate(start, goal).success,
            single.evaluate(goal, goal).success,
        ]
        np.testing.assert_allclose(
            out["chamfer_distance"],
            [
                single.evaluate(start, goal).metrics["chamfer_distance"],
                single.evaluate(goal, goal).metrics["chamfer_distance"],
            ],
        )

    def test_evaluate_needs_no_simulator(self):
        env = RopeVectorAgentEnv(2)
        env.evaluate(np.stack([straight_rope()] * 2), [straight_rope()] * 2)
        assert env._scene is None

    def test_goals_are_per_seed(self):
        env = RopeVectorAgentEnv(3)
        starts = np.stack([straight_rope()] * 3)
        goals = env.sample_random_goal_state([0, 1, 2], starts)
        assert goals.shape == starts.shape
        assert not np.allclose(goals[0], goals[1])


# --- sim-backed: needs the envs-isaaclab extra and a CUDA device ----------------


@pytest.fixture
def batched(rope_sim):
    env = RopeVectorAgentEnv(4, render_obs=False)
    env.sample_random_start_state([0, 1, 2, 3])
    yield env
    env.close()


@pytest.mark.gpu
@pytest.mark.env
def test_start_states_are_per_seed_and_settled(batched):
    states = batched.sample_random_start_state([0, 1, 2, 3])
    assert states.shape == (4, batched.scene_config.rope_segments * rs.STATE_STRIDE)
    assert np.isfinite(states).all()
    spread = [rs.chamfer_distance(rs.positions(states[0]), rs.positions(s)) for s in states[1:]]
    assert min(spread) > 0.01, "different seeds produced the same start rope"


@pytest.mark.gpu
@pytest.mark.env
def test_worlds_do_not_influence_each_other(batched):
    """The property that would fail silently.

    Worlds are replicated without spatial offset, so they occupy the same
    coordinates and rely entirely on Newton keeping them in separate collision
    groups. If that broke, one world's arm would shove its neighbour's rope and
    the result would still look like plausible physics.
    """
    starts = batched.sample_random_start_state([0, 0, 0, 0])
    action = np.array([0.50, -0.18, 0.50, 0.14], dtype=np.float32)

    batched.reset([0] * 4, starts)
    _, alone = batched.step(np.tile(action, (4, 1, 1)))
    solo = alone[0, -1]

    # Same action in world 0, different ones everywhere else.
    others = batched.sample_random_action([1, 2, 3], starts[1:])
    mixed = np.concatenate([action[None], others])[:, None, :]
    batched.reset([0] * 4, starts)
    _, together = batched.step(mixed)

    assert rs.chamfer_distance(rs.positions(solo), rs.positions(together[0, -1])) < NOISE_M, (
        "world 0's outcome changed when its neighbours acted differently"
    )
    moved = [
        rs.chamfer_distance(rs.positions(starts[i]), rs.positions(together[i, -1]))
        for i in (1, 2, 3)
    ]
    assert max(moved) > 0.01, "the neighbours did nothing, so the check proved nothing"


@pytest.mark.gpu
@pytest.mark.env
def test_identical_actions_give_identical_worlds(batched):
    starts = batched.sample_random_start_state([0, 0, 0, 0])
    batched.reset([0] * 4, starts)
    _, states = batched.step(np.tile(np.array([0.50, -0.18, 0.50, 0.14]), (4, 1, 1)))
    final = states[:, -1]
    spread = [rs.chamfer_distance(rs.positions(final[0]), rs.positions(s)) for s in final[1:]]
    assert max(spread) < NOISE_M


@pytest.mark.gpu
@pytest.mark.env
def test_step_shapes_and_finiteness(batched):
    starts = batched.sample_random_start_state([0, 1, 2, 3])
    obs, states = batched.reset([0, 1, 2, 3], starts)
    assert states.shape == starts.shape
    assert obs["proprio"].shape == (4, 1)

    actions = np.stack([batched.sample_random_action([i], starts[i : i + 1])[0] for i in range(4)])
    obs, states = batched.step(np.repeat(actions[:, None, :], 2, axis=1))
    assert states.shape == (4, 2, starts.shape[1])
    assert obs["proprio"].shape == (4, 2, 1)
    assert np.isfinite(states).all()
    assert batched.scene._renderer is None


@pytest.mark.gpu
@pytest.mark.env
def test_reset_recovers_a_corrupted_simulator(batched):
    """The RL baseline's divergence recovery assumes a reset heals a NaN'd sim.

    If it did not, one non-finite push would poison every later episode with
    NaN observations and the run would degrade silently instead of failing. The
    claim is that reset rewrites every body pose from finite states, zeroes
    velocities and clears the solver history, so nothing survives it.
    """
    starts = batched.sample_random_start_state([0, 1, 2, 3])
    batched.reset([0, 1, 2, 3], starts)

    scene = batched.scene
    poisoned = scene.state_0.body_q.numpy().copy()
    poisoned[:] = np.nan
    scene.state_0.body_q.assign(poisoned)
    assert not np.isfinite(scene.state_0.body_q.numpy()).all()

    _, states = batched.reset([0, 1, 2, 3], starts)
    assert np.isfinite(states).all(), "reset did not clear the NaN state"
    # And the sim must still step sanely afterwards, not merely read back finite.
    _, stepped = batched.step(batched.sample_random_action([0, 1, 2, 3], states)[:, None, :])
    assert np.isfinite(stepped).all()


@pytest.mark.gpu
@pytest.mark.env
def test_batching_does_not_change_the_task(rope_sim):
    """One world in the batched env must reproduce the single-env task.

    Same seed, same action: batching is a throughput change, not a physics one.

    Scored against the sim's own run-to-run spread, measured in this same test
    rather than hard-coded, because a fixed threshold here is a flake generator:
    two identical single-env pushes differ by 2-3 mm of Chamfer under
    ``mujoco_chain``, and single-vs-batched spans 0.7-8.1 mm — the two
    distributions overlap completely. What this can still catch is a real
    difference, which is centimetres: a wrong solver budget, a lost contact pair,
    a world reading its neighbour's state.
    """
    single = RopeAgentEnv()
    vector = RopeVectorAgentEnv(1, render_obs=False)
    start_single = single.sample_random_start_state(5)

    action = np.array([0.50, -0.18, 0.50, 0.14], dtype=np.float32)

    def pushed_single():
        single.reset(5, start_single)
        return single.step(action[None])[1][-1]

    reference = pushed_single()
    floor = rs.chamfer_distance(rs.positions(reference), rs.positions(pushed_single()))

    single.close()
    start_batch = vector.sample_random_start_state([5])
    assert rs.chamfer_distance(rs.positions(start_single), rs.positions(start_batch[0])) < NOISE_M
    vector.reset([5], start_batch)
    _, v_states = vector.step(action[None, None, :])
    cross = rs.chamfer_distance(rs.positions(reference), rs.positions(v_states[0, -1]))
    assert cross < max(4.0 * floor, 0.010), (
        f"batched world diverged {cross:.4f} m from the single env, against a "
        f"{floor:.4f} m floor between two runs of the single env itself"
    )
    single.close()
    vector.close()


@pytest.mark.gpu
@pytest.mark.env
def test_batched_camera_isolation(rope_sim):
    env = RopeVectorAgentEnv(2)
    try:
        starts = env.sample_random_start_state([0, 1])
        first, _ = env.reset([0, 1], starts)
        assert first["visual"].shape == (2, 224, 224, 3)
        assert not np.array_equal(first["visual"][0], first["visual"][1])
        starts[1] = env.sample_random_goal_state([2], starts[1:])[0]
        second, _ = env.reset([0, 1], starts)
        np.testing.assert_array_equal(first["visual"][0], second["visual"][0])
        assert not np.array_equal(first["visual"][1], second["visual"][1])
    finally:
        env.close()


def test_native_corruption_changes_only_visual_observations():
    from types import SimpleNamespace

    env = RopeVectorAgentEnv(2, corruption="dark")
    env._scene = SimpleNamespace(
        render=lambda view: np.full((2, 4, 4, 3), 100, dtype=np.uint8),
        close=lambda: None,
    )
    try:
        obs = env._obs()
        np.testing.assert_array_equal(obs["visual"], 50)
        np.testing.assert_array_equal(obs["proprio"], np.zeros((2, 1)))
    finally:
        env.close()


def test_no_render_with_corruption_stays_simulator_free():
    env = RopeVectorAgentEnv(2, render_obs=False, corruption="dark")
    assert env._obs()["visual"].shape == (2, 0, 0, 3)
    assert env._scene is None


@pytest.mark.gpu
@pytest.mark.env
def test_short_push_keeps_its_own_completion_state(rope_sim):
    env = RopeVectorAgentEnv(2, render_obs=False)
    try:
        starts = env.sample_random_start_state([0, 0])
        env.reset([0, 0], starts)
        scene = env.scene
        actions = np.array([[0.50, -0.02, 0.50, 0.02], [0.32, -0.34, 0.72, 0.34]])
        lengths = [
            len(scene._push_targets(action, tip, home, cloud)[0])
            for action, tip, home, cloud in zip(
                actions, scene._tip, scene._home_tip, scene.object_cloud(), strict=True
            )
        ]
        assert lengths[1] > lengths[0] + 30
        deadline = lengths[0] + scene.cfg.settle_frames
        arrays = [
            scene.state_0.body_q,
            scene.state_0.body_qd,
            scene.state_0.joint_q,
            scene.state_0.joint_qd,
            scene.ik_joint_q,
            scene._control_target_q,
        ]
        saved: list[np.ndarray] = []
        frame = 0

        def capture():
            nonlocal frame
            frame += 1
            if frame == deadline:
                saved.extend(a.numpy().reshape(2, -1)[0].copy() for a in arrays)

        scene.push(actions, on_frame=capture)
        assert frame == max(lengths) + scene.cfg.settle_frames
        assert len(saved) == len(arrays)
        for array, expected in zip(arrays, saved, strict=True):
            np.testing.assert_array_equal(array.numpy().reshape(2, -1)[0], expected)
    finally:
        env.close()

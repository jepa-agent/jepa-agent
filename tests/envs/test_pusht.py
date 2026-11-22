import numpy as np
import pytest

pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.corruption import CorruptionWrapper, corrupt_frames
from jepa_agent.envs.pusht import PushTAgentEnv
from jepa_agent.envs.pusht.wrapper import block_geometry
from jepa_agent.envs.registration import make_env

pytestmark = pytest.mark.env

RENDER = 64  # keep rendering cheap in CI


def make(**kwargs):
    return PushTAgentEnv(render_size=RENDER, **kwargs)


def test_satisfies_agent_env_protocol():
    assert isinstance(make(), AgentEnv)


def test_reset_is_deterministic():
    env = make()
    init = env.sample_random_start_state(seed=7)
    obs_a, state_a = env.reset(seed=3, state=init)
    obs_b, state_b = env.reset(seed=3, state=init)
    assert np.array_equal(state_a, state_b)
    assert np.array_equal(obs_a["visual"], obs_b["visual"])
    assert obs_a["visual"].dtype == np.uint8
    assert obs_a["visual"].shape == (RENDER, RENDER, 3)
    assert obs_a["proprio"].shape == (4,)  # x, y + velocities


def test_step_contract():
    env = make()
    init = env.sample_random_start_state(seed=0)
    _, state_0 = env.reset(seed=0, state=init)
    obses, states = env.step(np.zeros((5, 2)))
    assert obses["visual"].shape == (5, RENDER, RENDER, 3)  # one frame per action
    assert states.shape[0] == 5
    assert np.array_equal(state_0[:2], init[:2])


def test_physics_moves_the_agent():
    env = make()
    init = env.sample_random_start_state(seed=1)
    _, state_0 = env.reset(seed=1, state=init)
    _, states = env.step(np.full((10, 2), 0.5))
    assert not np.allclose(state_0[:2], states[-1][:2])


def test_shape_kwarg_changes_block():
    base = make()
    shifted = make(shape="L")
    assert shifted.sim.shape == "L"
    init = base.sample_random_start_state(seed=5)
    obs_t, _ = base.reset(seed=5, state=init)
    obs_l, _ = shifted.reset(seed=5, state=init)
    assert not np.array_equal(obs_t["visual"], obs_l["visual"])


def test_color_kwargs_change_colors():
    init = make().sample_random_start_state(seed=5)
    obs_a, _ = make().reset(seed=5, state=init)
    shifted = make(color="Crimson", agent_color="Gold")
    obs_b, _ = shifted.reset(seed=5, state=init)
    assert not np.array_equal(obs_a["visual"], obs_b["visual"])


def test_unknown_knob_raises():
    with pytest.raises(TypeError, match="density_scale"):
        make(density_scale=2.0)  # a dynamics knob PushT does not have


def test_start_and_goal_samplers_follow_the_sim_stream():
    env = make()
    start = env.sample_random_start_state(seed=3)
    # the start is the sim's own random reset for that seed
    env.sim.reset_to_state = None
    env.sim.seed(3)
    _, info = env.sim.reset()
    np.testing.assert_allclose(start[:4], info["state"][:4])
    # the sim reports the block angle wrapped to [0, 2pi); the draw is unwrapped
    angle_diff = (start[4] - info["state"][4] + np.pi) % (2 * np.pi) - np.pi
    assert abs(angle_diff) < 1e-6
    goal = env.sample_random_goal_state(3, start)
    assert goal.shape == start.shape and not np.array_equal(goal[:4], start[:4])
    np.testing.assert_array_equal(goal, env.sample_random_goal_state(3, start))


def test_reset_params_set_the_block():
    env = make()
    init = env.sample_random_start_state(seed=2)
    obs_t, _ = env.reset(seed=2, state=init)
    obs_sq, _ = env.reset(seed=2, state=init, shape="square", color="Crimson")
    assert env.sim.shape == "square" and env.sim.color == "Crimson"
    assert not np.array_equal(obs_t["visual"], obs_sq["visual"])
    obs_again, _ = env.reset(seed=2, state=init)  # knobs left out revert to the constructor values
    assert env.sim.shape == "T" and env.sim.color == "LightSlateGray"
    assert np.array_equal(obs_t["visual"], obs_again["visual"])


class TestSuccessCriterion:
    """success iff ||goal[:4] - cur[:4]|| < 20 px AND wrapped angle diff < pi/9.

    Boundary tests pinning a science constant — see docs/envs/pusht.md.
    """

    GOAL = np.array([100.0, 100.0, 200.0, 200.0, 1.0, 0.0, 0.0])

    @pytest.fixture(scope="class")
    def env(self):
        return make()

    def at(self, pos_diff=0.0, angle_diff=0.0, vel=0.0):
        cur = self.GOAL.copy()
        cur[0] += pos_diff  # move the agent along x
        cur[4] += angle_diff
        cur[5:] = vel
        return cur

    def test_position_threshold_is_20px(self, env):
        assert env.evaluate(self.at(pos_diff=19.9), self.GOAL).success
        assert not env.evaluate(self.at(pos_diff=20.1), self.GOAL).success

    def test_position_is_joint_over_agent_and_block(self, env):
        cur = self.GOAL.copy()
        cur[:4] += 10.1  # each of the 4 position dims off by ~10 -> joint norm > 20
        assert not env.evaluate(cur, self.GOAL).success

    def test_angle_threshold_is_pi_over_9(self, env):
        assert env.evaluate(self.at(angle_diff=np.pi / 9 - 1e-3), self.GOAL).success
        assert not env.evaluate(self.at(angle_diff=np.pi / 9 + 1e-3), self.GOAL).success

    def test_angle_difference_wraps(self, env):
        # 2*pi - 0.1 apart on the raw values is only 0.1 apart on the circle
        assert env.evaluate(self.at(angle_diff=2 * np.pi - 0.1), self.GOAL).success

    def test_unwrapped_goal_angle_does_not_bypass_orientation(self, env):
        # Goal angles can arrive unwrapped (the random start/goal samplers draw
        # randn()*2pi - pi). A raw difference above 2pi made min(d, 2pi - d)
        # negative, so any orientation passed the check vacuously.
        assert not env.evaluate(self.at(angle_diff=2 * np.pi + np.pi / 2), self.GOAL).success
        # a genuinely aligned unwrapped angle still succeeds
        assert env.evaluate(self.at(angle_diff=-2 * np.pi + 0.05), self.GOAL).success

    def test_success_requires_both_conditions(self, env):
        assert not env.evaluate(
            self.at(pos_diff=19.9, angle_diff=np.pi / 9 + 1e-3), self.GOAL
        ).success
        assert not env.evaluate(
            self.at(pos_diff=20.1, angle_diff=np.pi / 9 - 1e-3), self.GOAL
        ).success
        assert env.evaluate(self.at(pos_diff=19.9, angle_diff=np.pi / 9 - 1e-3), self.GOAL).success

    def test_velocities_excluded_from_success_but_in_state_dist(self, env):
        still = env.evaluate(self.at(), self.GOAL)
        racing = env.evaluate(self.at(vel=100.0), self.GOAL)
        assert still.success and racing.success
        assert racing.metrics["state_dist"] > still.metrics["state_dist"] + 100


class TestMeasure:
    """``measure``: the gap ``evaluate`` thresholds, the block's motion to its
    goal pose, and contact from the sim's own block geometry."""

    BLOCK = np.array([256.0, 256.0])

    @staticmethod
    def _state(agent_xy, block_xy=(256.0, 256.0), angle=0.0):
        return np.array([*agent_xy, *block_xy, angle, 0.0, 0.0])

    def test_goal_distance_is_what_evaluate_thresholds(self):
        env = PushTAgentEnv()
        start = self._state((100.0, 100.0), (300.0, 300.0), 0.5)
        goal = self._state((110.0, 100.0), (300.0, 316.0), 0.5 + 0.2)
        out = env.measure(start, goal)
        assert set(out) == {"goal_distance", "block_distance", "block_rotation", "contact"}
        assert out["goal_distance"] == pytest.approx(np.hypot(10.0, 16.0))
        assert out["block_distance"] == pytest.approx(16.0)
        assert out["block_rotation"] == pytest.approx(0.2)
        # evaluate's success is goal_distance < 20 px together with the angle test
        near = self._state((112.0, 100.0), (300.0, 310.0), 0.6)
        for state in (start, near):
            m = env.measure(state, goal)
            expected = bool(m["goal_distance"] < 20 and m["block_rotation"] < np.pi / 9)
            assert env.evaluate(state, goal).success is expected
        assert env.evaluate(near, goal).success is True
        with pytest.raises(TypeError):
            env.measure(start, None)
        env.close()

    def test_rotation_takes_the_shorter_arc(self):
        env = PushTAgentEnv()
        start, goal = self._state((0, 0), angle=0.0), self._state((0, 0), angle=2 * np.pi - 0.3)
        out = env.measure(start, goal)
        assert out["block_rotation"] == pytest.approx(0.3)
        env.close()

    def test_contact_follows_the_block_pose_and_shape(self):
        # shape T: a 30 x 90 stem above a 120 x 30 crossbar, body origin at the bar
        env = PushTAgentEnv()
        bx, by = self.BLOCK
        goal = self._state((0.0, 0.0))
        pieces, radius = block_geometry("T")
        assert len(pieces) == 2 and radius == 15.0
        states = np.stack(
            [
                self._state((bx, by + 60.0)),  # inside the stem
                self._state((bx, by + 120.0 + radius + 0.5)),  # within the slop of the top edge
                self._state((bx, by + 120.0 + radius + 1.5)),  # just beyond it
                self._state((bx + 200.0, by)),  # far away
            ]
        )
        assert env.measure(states, goal)["contact"].tolist() == [1.0, 1.0, 0.0, 0.0]
        # Rotated by pi/2 the stem points along -x: an offset along -x is inside
        # it, one of 100 px along +y clears the crossbar.
        rotated = np.stack(
            [
                self._state((bx, by + 100.0), angle=np.pi / 2),
                self._state((bx - 60.0, by), angle=np.pi / 2),
            ]
        )
        assert env.measure(rotated, goal)["contact"].tolist() == [0.0, 1.0]
        # The episode's shape decides: after a reset to "+", the T's stem tip is empty space.
        env.reset(0, self._state((50.0, 50.0), (bx, by)), shape="+")
        assert len(block_geometry("+")[0]) == 3
        assert env.measure(self._state((bx, by + 110.0)), goal)["contact"] == 0.0
        env.close()


def test_make_env_registry():
    env = make_env("pusht", render_size=RENDER)
    assert isinstance(env, PushTAgentEnv)
    with pytest.raises(ValueError, match="Unknown env"):
        make_env("nope")


def test_make_env_installs_corruption_wrapper():
    env = make_env("pusht", corruption="dark", render_size=RENDER)
    assert isinstance(env, CorruptionWrapper)
    inner = env.env
    assert isinstance(inner, PushTAgentEnv)
    init = env.sample_random_start_state(seed=0)
    obs, _ = env.reset(seed=0, state=init)
    inner_obs, _ = inner.reset(seed=0, state=init)
    assert np.array_equal(obs["visual"], corrupt_frames(inner_obs["visual"], "dark"))


def test_gymnasium_registration():
    import gymnasium

    # deprecated rather than re-pointed: gymnasium names the v1 id
    with pytest.warns(DeprecationWarning, match="v1"):
        env = gymnasium.make("jepa_agent/PushT-v0", render_size=RENDER)
    obs, info = env.reset(seed=0)
    assert "state" in info
    assert obs["visual"].shape == (RENDER, RENDER, 3)


def test_gymnasium_v1_id_is_the_goal_episode_env():
    """The v1 id builds the gym view over the AgentEnv, with gymnasium's own
    env checker on, and forwards make's keywords."""
    import gymnasium

    from jepa_agent.envs.gym_env import GymEnv

    env = gymnasium.make("jepa_agent/PushT-v1", render_size=RENDER, max_env_steps=2)
    assert isinstance(env.unwrapped, GymEnv)
    assert isinstance(env.unwrapped.world, PushTAgentEnv)
    obs, info = env.reset(seed=0)
    assert obs["visual"].shape == (RENDER, RENDER, 3)
    assert info["goal"]["visual"].shape == (RENDER, RENDER, 3)
    assert "state" not in info  # the goal state stays inside the env
    # not the sim's [0, 512] position box: the wrapper's actions are offsets
    space = env.action_space
    assert isinstance(space, gymnasium.spaces.Box)
    assert np.isinf(space.low).all() and space.shape == (2,)
    action = env.action_space.sample()
    obs, reward, _, truncated, info = env.step(action)
    assert reward in (0.0, 1.0) and "state_dist" in info["metrics"]
    assert not truncated
    _, _, _, truncated, _ = env.step(action)
    assert truncated
    env.close()


class TestCorruptions:
    def test_deterministic_given_seed(self):
        frames = np.random.RandomState(0).randint(0, 255, (2, 16, 16, 3), dtype=np.uint8)
        a = corrupt_frames(frames, "snp5", seed=1)
        b = corrupt_frames(frames, "snp5", seed=1)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, corrupt_frames(frames, "snp5", seed=2))

    def test_dark_scales_pixels(self):
        frames = np.full((4, 4, 3), 200, dtype=np.uint8)
        assert np.array_equal(corrupt_frames(frames, "dark"), np.full((4, 4, 3), 100))

    def test_none_passthrough(self):
        frames = np.zeros((4, 4, 3), dtype=np.uint8)
        assert corrupt_frames(frames, None) is frames

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown corruption"):
            corrupt_frames(np.zeros((4, 4, 3), dtype=np.uint8), "fog")

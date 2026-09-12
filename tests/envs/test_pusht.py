import numpy as np
import pytest

pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.corruption import CorruptionWrapper, corrupt_frames
from jepa_agent.envs.pusht import PushTAgentEnv
from jepa_agent.envs.registration import make_env
from jepa_agent.modalities import Modality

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
    assert np.array_equal(obs_a[Modality.VISUAL], obs_b[Modality.VISUAL])
    assert obs_a[Modality.VISUAL].dtype == np.uint8
    assert obs_a[Modality.VISUAL].shape == (RENDER, RENDER, 3)
    assert obs_a[Modality.PROPRIO].shape == (4,)  # x, y + velocities


def test_step_contract():
    env = make()
    init = env.sample_random_start_state(seed=0)
    _, state_0 = env.reset(seed=0, state=init)
    obses, states = env.step(np.zeros((5, 2)))
    assert obses[Modality.VISUAL].shape == (5, RENDER, RENDER, 3)  # one frame per action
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
    assert not np.array_equal(obs_t[Modality.VISUAL], obs_l[Modality.VISUAL])


def test_color_kwargs_change_colors():
    init = make().sample_random_start_state(seed=5)
    obs_a, _ = make().reset(seed=5, state=init)
    shifted = make(color="Crimson", agent_color="Gold")
    obs_b, _ = shifted.reset(seed=5, state=init)
    assert not np.array_equal(obs_a[Modality.VISUAL], obs_b[Modality.VISUAL])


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
    assert not np.array_equal(obs_t[Modality.VISUAL], obs_sq[Modality.VISUAL])
    obs_again, _ = env.reset(seed=2, state=init)  # knobs left out revert to the constructor values
    assert env.sim.shape == "T" and env.sim.color == "LightSlateGray"
    assert np.array_equal(obs_t[Modality.VISUAL], obs_again[Modality.VISUAL])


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
    assert np.array_equal(obs[Modality.VISUAL], corrupt_frames(inner_obs[Modality.VISUAL], "dark"))


def test_gymnasium_registration():
    import gymnasium

    env = gymnasium.make("jepa_agent/PushT-v0", render_size=RENDER)
    obs, info = env.reset(seed=0)
    assert "state" in info
    assert obs[Modality.VISUAL].shape == (RENDER, RENDER, 3)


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


def test_explicit_null_clears_goal_color_but_omission_restores_default():
    env = PushTAgentEnv(render_size=32, goal_color="Red")
    try:
        state = env.sample_random_start_state(3)
        env.reset(3, state, goal_color=None)
        assert env.sim.goal_color_override is None
        env.reset(3, state)
        assert env.sim.goal_color_override == "Red"
    finally:
        env.close()


def test_environment_config_pins_constructor_and_sensor_defaults(tmp_path):
    from jepa_agent.envs.config import EnvConfig

    config = EnvConfig(name="pusht", kwargs={"color": "Red"}, corruption="dark").resolve()
    assert config.kwargs["with_velocity"] is True
    assert config.kwargs["render_size"] == 224
    assert config.kwargs["goal_color"] is None
    assert config.corruption_level == 0.5
    path = tmp_path / "env.yaml"
    config.save(path)
    restored = EnvConfig.load(path)
    assert restored == config
    assert restored.digest == config.digest
    assert "n_evals" not in restored.to_dict()

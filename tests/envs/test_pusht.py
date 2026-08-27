import numpy as np
import pytest

pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

from jepa_agent.envs import AgentEnv, ShapeShift, ShiftSpec, VisualShift
from jepa_agent.envs.corruption import CorruptionWrapper, corrupt_frames
from jepa_agent.envs.pusht import PushTAgentEnv
from jepa_agent.envs.registration import make_env

pytestmark = pytest.mark.env

RENDER = 64  # keep rendering cheap in CI


def make(shift=None):
    return PushTAgentEnv(shift=shift, render_size=RENDER)


def test_satisfies_agent_env_protocol():
    assert isinstance(make(), AgentEnv)


def test_prepare_is_deterministic():
    env = make()
    init, _goal = env.sample_random_init_goal_states(seed=7)
    obs_a, state_a = env.prepare(seed=3, init_state=init)
    obs_b, state_b = env.prepare(seed=3, init_state=init)
    assert np.array_equal(state_a, state_b)
    assert np.array_equal(obs_a["visual"], obs_b["visual"])
    assert obs_a["visual"].dtype == np.uint8
    assert obs_a["visual"].shape == (RENDER, RENDER, 3)
    assert obs_a["proprio"].shape == (4,)  # x, y + velocities


def test_rollout_contract():
    env = make()
    init, _ = env.sample_random_init_goal_states(seed=0)
    actions = np.zeros((5, 2))
    obses, states = env.rollout(seed=0, init_state=init, actions=actions)
    assert obses["visual"].shape == (6, RENDER, RENDER, 3)  # T+1 with initial frame
    assert states.shape[0] == 6
    assert np.array_equal(states[0][:2], init[:2])


def test_physics_moves_the_agent():
    env = make()
    init, _ = env.sample_random_init_goal_states(seed=1)
    _, states = env.rollout(seed=1, init_state=init, actions=np.full((10, 2), 0.5))
    assert not np.allclose(states[0][:2], states[-1][:2])


def test_shape_shift_changes_block():
    base = make()
    shifted = make(shift=ShiftSpec(shape=ShapeShift(shape="L")))
    assert shifted.sim.shape == "L"
    init, _ = base.sample_random_init_goal_states(seed=5)
    obs_t, _ = base.prepare(seed=5, init_state=init)
    obs_l, _ = shifted.prepare(seed=5, init_state=init)
    assert not np.array_equal(obs_t["visual"], obs_l["visual"])


def test_visual_shift_changes_colors():
    init, _ = make().sample_random_init_goal_states(seed=5)
    obs_a, _ = make().prepare(seed=5, init_state=init)
    shifted = make(shift=ShiftSpec(visual=VisualShift(color="Crimson", agent_color="Gold")))
    obs_b, _ = shifted.prepare(seed=5, init_state=init)
    assert not np.array_equal(obs_a["visual"], obs_b["visual"])


def test_unsupported_shift_axis_raises():
    from jepa_agent.envs import DynamicsShift

    with pytest.raises(ValueError, match="dynamics"):
        make(shift=ShiftSpec(dynamics=DynamicsShift(density_scale=2.0)))


def test_update_env_applies_at_next_prepare():
    env = make()
    env.update_env({"shape": "square", "color": "Crimson"})
    init, _ = env.sample_random_init_goal_states(seed=2)
    env.prepare(seed=2, init_state=init)
    assert env.sim.shape == "square"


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
        assert env.eval_state(self.GOAL, self.at(pos_diff=19.9)).success
        assert not env.eval_state(self.GOAL, self.at(pos_diff=20.1)).success

    def test_position_is_joint_over_agent_and_block(self, env):
        cur = self.GOAL.copy()
        cur[:4] += 10.1  # each of the 4 position dims off by ~10 -> joint norm > 20
        assert not env.eval_state(self.GOAL, cur).success

    def test_angle_threshold_is_pi_over_9(self, env):
        assert env.eval_state(self.GOAL, self.at(angle_diff=np.pi / 9 - 1e-3)).success
        assert not env.eval_state(self.GOAL, self.at(angle_diff=np.pi / 9 + 1e-3)).success

    def test_angle_difference_wraps(self, env):
        # 2*pi - 0.1 apart on the raw values is only 0.1 apart on the circle
        assert env.eval_state(self.GOAL, self.at(angle_diff=2 * np.pi - 0.1)).success

    def test_unwrapped_goal_angle_does_not_bypass_orientation(self, env):
        # Goal angles can arrive unwrapped (sample_random_init_goal_states draws
        # randn()*2pi - pi). A raw difference above 2pi made min(d, 2pi - d)
        # negative, so any orientation passed the check vacuously.
        assert not env.eval_state(self.GOAL, self.at(angle_diff=2 * np.pi + np.pi / 2)).success
        # a genuinely aligned unwrapped angle still succeeds
        assert env.eval_state(self.GOAL, self.at(angle_diff=-2 * np.pi + 0.05)).success

    def test_success_requires_both_conditions(self, env):
        assert not env.eval_state(
            self.GOAL, self.at(pos_diff=19.9, angle_diff=np.pi / 9 + 1e-3)
        ).success
        assert not env.eval_state(
            self.GOAL, self.at(pos_diff=20.1, angle_diff=np.pi / 9 - 1e-3)
        ).success
        assert env.eval_state(
            self.GOAL, self.at(pos_diff=19.9, angle_diff=np.pi / 9 - 1e-3)
        ).success

    def test_velocities_excluded_from_success_but_in_state_dist(self, env):
        still = env.eval_state(self.GOAL, self.at())
        racing = env.eval_state(self.GOAL, self.at(vel=100.0))
        assert still.success and racing.success
        assert racing.metrics["state_dist"] > still.metrics["state_dist"] + 100


def test_make_env_registry():
    env = make_env("pusht", render_size=RENDER)
    assert isinstance(env, PushTAgentEnv)
    with pytest.raises(ValueError, match="Unknown env"):
        make_env("nope")


def test_make_env_installs_corruption_wrapper():
    env = make_env(
        "pusht",
        shift=ShiftSpec(visual=VisualShift(corruption="dark")),
        render_size=RENDER,
    )
    assert isinstance(env, CorruptionWrapper)
    inner = env.env
    assert isinstance(inner, PushTAgentEnv)
    # the inner env received no visual axis (corruption was its only field)
    assert inner.shift.visual is None
    init, _ = env.sample_random_init_goal_states(seed=0)
    obs, _ = env.prepare(seed=0, init_state=init)
    inner_obs, _ = inner.prepare(seed=0, init_state=init)
    assert np.array_equal(obs["visual"], corrupt_frames(inner_obs["visual"], "dark"))


def test_gymnasium_registration():
    import gymnasium

    env = gymnasium.make("jepa_agent/PushT-v0", render_size=RENDER)
    obs, info = env.reset(seed=0)
    assert "state" in info
    assert obs["visual"].shape == (RENDER, RENDER, 3)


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

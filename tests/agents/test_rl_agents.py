"""RL baselines on the rope env: the task MDP and the rsl_rl adapter.

The algorithms are rsl_rl's and are tested there. What is ours — and what can go
silently wrong — is the MDP definition (action mapping, reward shape, start
legality) and our half of rsl_rl's env contract, above all ``time_outs``, which
decides whether a truncated episode is bootstrapped or treated as the end of the
world.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.agents.rl_agents.rope_task import (  # noqa: E402
    RopeGoalTask,
    RopeTaskConfig,
)
from jepa_agent.envs.rope.config import (  # noqa: E402
    START_CLEARANCE,
    WORKSPACE_X,
    WORKSPACE_Y,
)
from jepa_agent.envs.rope.vector import RopeVectorAgentEnv  # noqa: E402


@pytest.fixture
def task():
    """The sim is lazy, so a task can be built and its pure half exercised
    without Newton or a GPU anywhere in sight."""
    return RopeGoalTask(RopeVectorAgentEnv(3, render_obs=False), RopeTaskConfig(horizon=4))


class TestActionMapping:
    def test_corners_map_to_the_workspace_corners(self, task):
        """-1 and +1 must reach the box exactly: if the policy's range mapped to
        less than the workspace, whole pushes would be unreachable."""
        low = task.to_env_action(-np.ones((1, 4)))[0]
        high = task.to_env_action(np.ones((1, 4)))[0]
        np.testing.assert_allclose(low, [WORKSPACE_X[0], WORKSPACE_Y[0]] * 2, atol=1e-6)
        np.testing.assert_allclose(high, [WORKSPACE_X[1], WORKSPACE_Y[1]] * 2, atol=1e-6)

    def test_zero_maps_to_the_workspace_centre(self, task):
        centre = task.to_env_action(np.zeros((1, 4)))[0]
        expected = [
            0.5 * (WORKSPACE_X[0] + WORKSPACE_X[1]),
            0.5 * (WORKSPACE_Y[0] + WORKSPACE_Y[1]),
        ] * 2
        np.testing.assert_allclose(centre, expected, atol=1e-6)

    def test_out_of_range_actions_are_clipped_not_wrapped(self, task):
        """A Gaussian policy emits values outside [-1, 1] routinely."""
        far = task.to_env_action(np.full((1, 4), 5.0))[0]
        np.testing.assert_allclose(far, task.to_env_action(np.ones((1, 4)))[0])

    def test_start_is_projected_clear_of_the_rope(self, task):
        """A policy can aim a descent straight down onto the rope; the env's
        contact solver has never seen that (``sample_push_action`` guarantees
        ``START_CLEARANCE``) and it goes non-finite."""
        cloud = np.stack([np.linspace(0.40, 0.66, 12), np.zeros(12)], axis=1)
        on_the_rope = np.array([0.50, 0.0, 0.70, 0.0])
        cleared = RopeGoalTask._clear_start(on_the_rope, cloud)
        assert np.linalg.norm(cleared[:2] - cloud, axis=1).min() >= START_CLEARANCE - 1e-6
        np.testing.assert_allclose(cleared[2:], on_the_rope[2:])

    def test_a_clear_start_is_left_alone(self, task):
        cloud = np.stack([np.linspace(0.40, 0.66, 12), np.zeros(12)], axis=1)
        already_clear = np.array([0.50, 0.30, 0.70, 0.0])
        np.testing.assert_allclose(RopeGoalTask._clear_start(already_clear, cloud), already_clear)

    def test_start_exactly_on_a_segment_still_resolves(self, task):
        """No 'away' direction exists there, so a naive normalise divides by zero."""
        cloud = np.stack([np.linspace(0.40, 0.66, 12), np.zeros(12)], axis=1)
        dead_on = np.array([cloud[5][0], cloud[5][1], 0.70, 0.0])
        cleared = RopeGoalTask._clear_start(dead_on, cloud)
        assert np.isfinite(cleared).all()
        assert np.linalg.norm(cleared[:2] - cloud, axis=1).min() >= START_CLEARANCE - 1e-6

    def test_observation_dimension_matches_the_layout(self, task):
        # rope xy + goal xy + difference, per segment
        assert task.obs_dim == 6 * task.env.scene_config.rope_segments


class TestConfigs:
    def test_both_algorithms_are_offered(self):
        from jepa_agent.agents.rl_agents.configs import ALGORITHMS

        assert set(ALGORITHMS) == {"ppo", "flashsac"}

    def test_flashsac_declares_everything_the_algorithm_requires(self):
        """rsl_rl validates the runner config at construction; a missing
        ``replay`` section cost a smoke-test run to discover."""
        from jepa_agent.agents.rl_agents.configs import flashsac_cfg

        cfg = flashsac_cfg()
        for key in (
            "algorithm",
            "actor",
            "critic",
            "replay",
            "obs_groups",
            "multi_gpu",
            "torch_compile_mode",
        ):
            assert key in cfg, f"FlashSAC requires {key!r} in the runner config"

    def test_replay_warmup_exceeds_a_sample_batch(self):
        """Gradient steps begin once ``min_length`` is reached; below one batch
        the first updates would resample a handful of transitions repeatedly."""
        from jepa_agent.agents.rl_agents.configs import flashsac_cfg

        cfg = flashsac_cfg()
        assert cfg["replay"]["min_length"] >= cfg["replay"]["sample_batch_size"]
        assert cfg["replay"]["capacity"] > cfg["replay"]["min_length"]

    def test_critic_value_bracket_covers_the_reward_scale(self):
        """FlashSAC's critic is distributional: returns outside [min_v, max_v]
        land in the end bins and the value is silently wrong."""
        from jepa_agent.agents.rl_agents.configs import flashsac_cfg

        cfg = flashsac_cfg()
        # Reward is Chamfer closed in rope-lengths (order 1 across an episode)
        # plus at most one success bonus.
        plausible_return = 20 * 0.1 + 1.0
        assert cfg["critic"]["min_v"] <= -plausible_return
        assert cfg["critic"]["max_v"] >= plausible_return

    def test_both_algorithms_agree_on_the_observation_groups(self):
        """A silent difference here would make the two runs incomparable."""
        from jepa_agent.agents.rl_agents.configs import flashsac_cfg, ppo_cfg

        assert ppo_cfg()["obs_groups"] == flashsac_cfg()["obs_groups"]


# --- sim-backed --------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.env
def test_reward_telescopes_to_the_distance_closed():
    """Potential-based shaping has one defining property: over an episode the
    rewards sum to the total Chamfer closed (plus any success bonus). If that
    fails, the agent is being paid for something other than progress.
    """
    env = RopeVectorAgentEnv(2, render_obs=False)
    task = RopeGoalTask(env, RopeTaskConfig(horizon=3, success_bonus=0.0), seed=0)
    try:
        task.reset()
    except Exception as exc:
        pytest.skip(f"Newton rope sim unavailable: {exc}")

    start_chamfer = task._chamfer.copy()
    total = np.zeros(env.num_envs)
    rng = np.random.default_rng(0)
    for _ in range(3):
        _, reward, _, info = task.step(rng.uniform(-1, 1, size=(env.num_envs, 4)))
        total += reward
    closed = (start_chamfer - info["chamfer"]) / task.rope_length
    np.testing.assert_allclose(total, closed, atol=1e-5)
    env.close()


@pytest.mark.gpu
@pytest.mark.env
def test_rsl_adapter_reports_truncation_as_a_time_out():
    """The contract detail that would silently ruin training.

    Every termination here is the horizon expiring, never a terminal state. If
    ``extras["time_outs"]`` did not mark it, rsl_rl would stop bootstrapping the
    value at the episode boundary and the agent would be trained to believe the
    world ends every ``horizon`` pushes.
    """
    from jepa_agent.agents.rl_agents.rsl_env import RopeRslVecEnv

    env = RopeVectorAgentEnv(2, render_obs=False)
    task = RopeGoalTask(env, RopeTaskConfig(horizon=2), seed=0)
    try:
        vec = RopeRslVecEnv(task, device="cuda")
    except Exception as exc:
        pytest.skip(f"Newton rope sim unavailable: {exc}")

    obs = vec.get_observations()
    assert "policy" in obs and obs["policy"].shape == (2, task.obs_dim)

    actions = torch.zeros(2, task.action_dim, device=vec.device)
    _, _, done, _ = vec.step(actions)
    assert not done.any(), "episode ended before the horizon"
    assert int(vec.episode_length_buf.max().item()) == 1

    obs, reward, done, extras = vec.step(actions)
    assert done.all(), "the horizon did not end the episode"
    torch.testing.assert_close(extras["time_outs"], done)
    assert int(vec.episode_length_buf.max().item()) == 0, "episode length was not reset"
    assert torch.isfinite(obs["policy"]).all(), "post-reset observation is not finite"
    assert torch.isfinite(reward).all()
    # The log block feeds the dashboard; a NaN there is a real annoyance.
    assert all(np.isfinite(v) for v in extras["log"].values())
    env.close()

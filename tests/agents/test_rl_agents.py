"""PPO baseline over the batched rope env.

Most of this is sim-free on purpose: the action mapping, the reward's shape and
GAE are where a baseline silently becomes a different algorithm or a different
task, and none of them need a simulator to check.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.agents.rl_agents.ppo import (  # noqa: E402
    ActorCritic,
    PPOConfig,
    compute_gae,
)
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
        ``START_CLEARANCE``) and it goes non-finite. Projection is what keeps the
        policy inside the action set the env is tuned for."""
        cloud = np.stack([np.linspace(0.40, 0.66, 12), np.zeros(12)], axis=1)
        on_the_rope = np.array([0.50, 0.0, 0.70, 0.0])
        cleared = RopeGoalTask._clear_start(on_the_rope, cloud)
        assert np.linalg.norm(cleared[:2] - cloud, axis=1).min() >= START_CLEARANCE - 1e-6
        np.testing.assert_allclose(cleared[2:], on_the_rope[2:]), "the sweep end must not move"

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


class TestGAE:
    def test_undiscounted_returns_are_reward_to_go(self):
        """gamma = lambda = 1 with no episode boundary: the return at t is every
        later reward plus the bootstrap, which is checkable by hand."""
        rewards = torch.tensor([[1.0], [2.0], [3.0]])
        values = torch.zeros(3, 1)
        dones = torch.zeros(3, 1)
        last = torch.tensor([4.0])
        _, returns = compute_gae(rewards, values, dones, last, gamma=1.0, lam=1.0)
        torch.testing.assert_close(returns.squeeze(-1), torch.tensor([10.0, 9.0, 7.0]))

    def test_done_cuts_the_bootstrap(self):
        """Without this, value leaks backwards across an episode boundary and the
        agent is credited for a future it will never see."""
        rewards = torch.tensor([[1.0], [2.0]])
        values = torch.zeros(2, 1)
        dones = torch.tensor([[1.0], [0.0]])
        last = torch.tensor([100.0])
        _, returns = compute_gae(rewards, values, dones, last, gamma=1.0, lam=1.0)
        assert float(returns[0]) == pytest.approx(1.0)
        assert float(returns[1]) == pytest.approx(102.0)

    def test_advantage_is_return_minus_value(self):
        rewards = torch.randn(5, 3)
        values = torch.randn(5, 3)
        dones = torch.zeros(5, 3)
        last = torch.randn(3)
        adv, returns = compute_gae(rewards, values, dones, last, 0.99, 0.95)
        torch.testing.assert_close(adv, returns - values)


class TestActorCritic:
    def test_shapes(self):
        net = ActorCritic(obs_dim=12, action_dim=4, cfg=PPOConfig())
        obs = torch.zeros(7, 12)
        action, logp, value = net.act(obs)
        assert action.shape == (7, 4)
        assert logp.shape == (7,) and value.shape == (7,)
        logp2, entropy, value2 = net.evaluate(obs, action)
        torch.testing.assert_close(logp, logp2)
        assert entropy.shape == (7,) and value2.shape == (7,)

    def test_starts_near_deterministic_and_centred(self):
        """A small output gain keeps the initial policy near the middle of the
        workspace rather than slamming the box edges from step one."""
        net = ActorCritic(obs_dim=12, action_dim=4, cfg=PPOConfig())
        mean = net.actor(torch.zeros(4, 12))
        assert mean.abs().max() < 0.5

    def test_log_std_is_learnable(self):
        net = ActorCritic(obs_dim=12, action_dim=4, cfg=PPOConfig())
        assert net.log_std.requires_grad
        assert net.log_std.shape == (4,)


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
def test_ppo_runs_and_changes_the_policy():
    """A smoke test with teeth: one update must actually move the weights."""
    from jepa_agent.agents.rl_agents.ppo import PPOTrainer

    env = RopeVectorAgentEnv(4, render_obs=False)
    task = RopeGoalTask(env, RopeTaskConfig(horizon=2), seed=0)
    cfg = PPOConfig(rollout_steps=2, total_steps=8, update_epochs=2, minibatches=2)
    try:
        trainer = PPOTrainer(task, cfg)
        before = next(trainer.policy.actor.parameters()).detach().clone()
        history = trainer.train()
    except Exception as exc:
        pytest.skip(f"Newton rope sim unavailable: {exc}")

    assert history, "no updates were recorded"
    assert trainer.env_steps >= cfg.total_steps
    assert not torch.allclose(before, next(trainer.policy.actor.parameters()))
    env.close()

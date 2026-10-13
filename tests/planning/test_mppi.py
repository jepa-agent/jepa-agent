"""MPPI over a TD-MPC2-style model surface, checked against known dynamics."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.agents.base import Context, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.agents.episode import run_episode  # noqa: E402
from jepa_agent.agents.planning_agent import PlannerAgent  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.models import Encoder, WorldModel  # noqa: E402
from jepa_agent.planning.planners.base import BasePlanner  # noqa: E402
from jepa_agent.planning.planners.mppi import MPPIPlanner  # noqa: E402
from jepa_agent.planning.session import PlanningSession  # noqa: E402

HORIZON = 3


class _OneStream(Encoder):
    """The value model's encoder: the position as one visual token."""

    emb_dim = 2
    num_tokens = 1

    def forward(self, obs):
        return torch.as_tensor(np.asarray(obs["proprio"]), dtype=torch.float32).unsqueeze(2)


class LinearValueModel(WorldModel):
    """TD-MPC2 surface over known 2-D point dynamics: the latent IS the
    position, one step adds the action, and reward/Q are exact negative goal
    distances — so MPPI's value estimates are ground truth."""

    action_bound = 1.0
    action_scale = 1.0

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))  # device/freezing anchor
        self.heads = nn.ModuleDict()  # world-model consumer surface: no decoder probe

    def encode(self, obs):
        return torch.as_tensor(np.asarray(obs["proprio"]), dtype=torch.float32).unsqueeze(2)

    def next(self, z, action):
        return z + action

    def reward_value(self, z, action, z_goal):
        return -(z + action - z_goal).norm(dim=-1)

    def q_value(self, z, action, z_goal, target=False, reduce="mean"):
        return -(z + action - z_goal).norm(dim=-1)

    def pi(self, z, z_goal):
        direction = (z_goal - z).clamp(-self.action_bound, self.action_bound)
        zeros = torch.zeros(z.shape[0])
        return direction, {"mean": direction, "log_prob": zeros, "scaled_entropy": zeros}

    # world-model consumer surface (final eval + probes): one fused stream
    encoder = _OneStream()
    num_hist = 1

    def rollout(self, obs_0, act, predictor=None):
        z = self.encode({k: v[:, -1:] for k, v in obs_0.items() if v is not None})[:, 0, 0]
        latents = [z]
        for t in range(act.shape[1]):
            z = self.next(z, act[:, t])
            latents.append(z)
        return torch.stack(latents, dim=1).unsqueeze(2)


def make_obs(positions):
    positions = np.asarray(positions, dtype=np.float32)
    b = positions.shape[0]
    return {
        "visual": np.zeros((b, 1, 3, ph.RENDER, ph.RENDER), dtype=np.float32),
        "proprio": positions[:, None, :],
    }


def make_planner(**overrides):
    kwargs: dict = dict(
        horizon_fs_actions=HORIZON,
        wm=LinearValueModel(),
        objective_fn=None,
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
        num_samples=128,
        num_elites=16,
        num_pi_trajs=8,
        iterations=4,
    )
    kwargs.update(overrides)
    return MPPIPlanner(**kwargs)


def test_is_a_base_planner():
    planner = make_planner()
    assert isinstance(planner, BasePlanner)
    assert planner.horizon_fs_actions == HORIZON


def test_rejects_models_without_the_surface():
    with pytest.raises(TypeError, match="TD-MPC2-style"):
        make_planner(wm=ph.LinearWorldModel())


def test_rejects_a_missing_discount():
    """``discount: null`` in the shipped config means "the checkpoint's"; only the
    runner fills it, so a planner built directly must not defer the failure to the
    first value estimate."""
    with pytest.raises(ValueError, match="discount"):
        make_planner(discount=None)


def test_plans_toward_the_goal_within_bounds():
    torch.manual_seed(0)
    starts = [[0.0, 0.0], [1.0, -1.0]]
    goals = [[1.5, -0.5], [-0.5, 0.5]]
    planner = make_planner()
    actions, action_len = planner.plan(
        Context(obs=make_obs(starts), actions=torch.zeros(2, 0, 2)),
        ObsGoal(make_obs(goals)),
    )
    assert actions.shape == (2, HORIZON, 2)
    assert actions.abs().max() <= planner.wm.action_bound
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.15)


def test_rejects_non_obs_goals_and_multi_frame_context():
    planner = make_planner()
    context = Context(obs=make_obs([[0.0, 0.0]]), actions=torch.zeros(1, 0, 2))
    with pytest.raises(TypeError, match="ObsGoal"):
        planner.plan(context, TextGoal("push"))
    two_frames = Context(
        obs={k: np.repeat(v, 2, axis=1) for k, v in make_obs([[0.0, 0.0]]).items()},
        actions=torch.zeros(1, 1, 2),
    )
    with pytest.raises(ValueError, match="single frame"):
        planner.plan(two_frames, ObsGoal(make_obs([[1.0, 0.0]])))


def test_overlong_warm_start_is_truncated():
    torch.manual_seed(0)
    planner = make_planner(iterations=1, num_samples=8, num_elites=4, num_pi_trajs=0)
    warm = torch.rand(1, HORIZON + 4, 2)  # longer than the horizon
    actions, _ = planner.plan(
        Context(obs=make_obs([[0.0, 0.0]]), actions=torch.zeros(1, 0, 2)),
        ObsGoal(make_obs([[1.0, 0.0]])),
        warm_start=warm,
    )
    assert actions.shape == (1, HORIZON, 2)


def test_drives_run_episode_to_the_goal():
    """PlannerAgent(MPPI) through the episode driver on the dummy point env."""
    torch.manual_seed(0)
    env = SyncVectorAgentEnv([ph.DummyAgentEnv])
    start, goal = np.array([[0.0, 0.0]]), np.array([[1.4, -0.8]])
    obs_0, _ = env.reset([0], start, [{}])
    agent = PlannerAgent(make_planner(), n_taken_fs_actions=1)
    episode = run_episode(
        agent,
        env,
        {k: np.asarray(v)[:, None] for k, v in obs_0.items()},  # one frame of context
        ObsGoal(make_obs(goal)),
        ph.make_action_spec(),
        tasks=goal,
        max_replans=6,
    )
    assert episode.done.all()
    assert np.isfinite(episode.env_steps_to_success[0])


def test_session_end_to_end_with_mppi(tmp_path, monkeypatch):
    """The full evaluation path over an MPPI arm: session construction from
    the planner=mppi config shape, episodes through run_episode, final eval."""
    import random

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(2)])
    session = PlanningSession(
        {
            "seed": 3,
            "n_evals": 2,
            "task_source": "dset",
            "goal_H": 3,
            "max_replans": 4,
            "agent": {
                "name": "planner",
                "n_taken_env_steps": 1,
                "per_sample": False,
                "reuse_actions": True,
                "adapt": None,
            },
            "planner": {
                "_target_": "jepa_agent.planning.planners.mppi.MPPIPlanner",
                "horizon_env_steps": 3,
                "num_samples": 64,
                "num_elites": 8,
                "num_pi_trajs": 4,
                "iterations": 3,
            },
            "objective": {
                "_target_": "jepa_agent.planning.objectives.create_objective_fn",
                "alpha": 1.0,
                "base": 1.0,
                "mode": "last",
            },
            "n_plot_samples": 1,
            "decode_for_viz": False,
        },
        wm=LinearValueModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    logs = session.perform_planning()
    assert logs["final_eval/success_rate"] == 1.0
    env.close()


def test_plan_returns_fs_actions_when_the_model_rescales():
    """A model with ``action_scale`` plans in its own units and hands back fs actions:
    the same seed gives exactly ``scale`` times the plan of an unscaled model."""
    context = Context(obs=make_obs([[0.0, 0.0]]), actions=torch.zeros(1, 0, 2))
    goal = ObsGoal(make_obs([[1.0, 0.5]]))
    warm = torch.rand(1, HORIZON, 2) * 0.5  # fs units; the scaled model sees warm / scale
    torch.manual_seed(0)
    plain, _ = make_planner().plan(context, goal, warm_start=warm)
    scaled_model = LinearValueModel()
    scaled_model.action_scale = 2.0
    torch.manual_seed(0)
    scaled, _ = make_planner(wm=scaled_model).plan(context, goal, warm_start=2.0 * warm)
    assert torch.allclose(scaled, 2.0 * plain, atol=1e-6)


def test_planner_discount_follows_the_checkpoint():
    """``discount: null`` takes the checkpoint's training discount (0.99 without one);
    an explicit number wins, and planners without a discount are untouched."""
    from omegaconf import OmegaConf

    from jepa_agent.planning.runner import fill_planner_discount

    cfg = OmegaConf.create({"discount": None})
    fill_planner_discount(cfg, {"discount": 0.95})
    assert cfg.discount == 0.95
    cfg = OmegaConf.create({"discount": None})
    fill_planner_discount(cfg, {})
    assert cfg.discount == 0.99
    cfg = OmegaConf.create({"discount": 0.97})
    fill_planner_discount(cfg, {"discount": 0.95})
    assert cfg.discount == 0.97
    cfg = OmegaConf.create({"lr": 0.1})
    fill_planner_discount(cfg, {"discount": 0.95})
    assert "discount" not in cfg


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_explicit_bounds_cover_gaussian_policy_terminal_and_execution(scale):
    model = LinearValueModel()
    model.action_scale = scale
    seen = []
    for name in ("next", "reward_value", "q_value"):
        original = getattr(model, name)

        def record(z, action, *args, _original=original, **kwargs):
            seen.append(action.detach().clone() * scale)
            return _original(z, action, *args, **kwargs)

        setattr(model, name, record)
    planner = make_planner(wm=model, raw_action_low=[-0.2, 0.1], raw_action_high=[0.3, 0.4])
    torch.manual_seed(0)
    actions, _ = planner.plan(
        Context(obs=make_obs([[0.0, 0.0]]), actions=torch.zeros(1, 0, 2)),
        ObsGoal(make_obs([[10.0, -10.0]])),
        warm_start=torch.full((1, HORIZON, 2), 20.0),
    )
    assert seen
    for value in [*seen, actions]:
        assert (value >= torch.tensor([-0.2, 0.1])).all()
        assert (value <= torch.tensor([0.3, 0.4])).all()

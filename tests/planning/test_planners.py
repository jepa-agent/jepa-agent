"""Flat planners behind BasePlanner: pure optimizers over one
plan — Context/Goal in, actions out; no loop, no env, no evaluator."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.base import Context, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.planning.objectives import create_objective_fn  # noqa: E402
from jepa_agent.planning.planners.base import BasePlanner  # noqa: E402
from jepa_agent.planning.planners.cem import CEMPlanner  # noqa: E402
from jepa_agent.planning.planners.gd import GDPlanner  # noqa: E402


def make_obs(proprios):
    """(b, 2) positions -> single-frame obs dict."""
    proprios = np.asarray(proprios, dtype=np.float32)
    b = proprios.shape[0]
    return {
        "visual": np.zeros((b, 1, ph.RENDER, ph.RENDER, 3), dtype=np.uint8),
        "proprio": proprios[:, None, :],
    }


def make_context(proprios, k_frames=1):
    obs = make_obs(proprios)
    if k_frames > 1:
        obs = {key: np.repeat(val, k_frames, axis=1) for key, val in obs.items()}
    return Context(obs=obs, actions=torch.zeros(len(proprios), k_frames - 1, ph.STATE_DIM))


def make_gd(**overrides):
    kwargs = dict(
        horizon_fs_actions=4,
        action_noise=0.0,
        sample_type="randn",
        lr=0.2,
        opt_steps=60,
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )
    kwargs.update(overrides)
    return GDPlanner(**kwargs)


def test_planners_satisfy_planner_like():
    gd = make_gd()
    assert isinstance(gd, BasePlanner)
    assert gd.horizon_fs_actions == 4


def test_gd_converges_to_goal():
    torch.manual_seed(0)
    starts = [[0.0, 0.0], [0.5, -0.5]]
    goals = [[1.0, 0.0], [0.0, 1.0]]
    planner = make_gd()
    actions, action_len = planner.plan(make_context(starts), ObsGoal(make_obs(goals)))
    assert actions.shape == (2, 4, 2)
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.detach().sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.1)


def test_gd_warm_start_keeps_prefix():
    torch.manual_seed(0)
    planner = make_gd(lr=0.0, opt_steps=1)
    warm = torch.full((1, 2, 2), 0.25)
    actions = planner.init_actions(1, warm)
    assert actions.shape == (1, 4, 2)
    assert torch.equal(actions[:, :2], warm)


def test_gd_warm_start_is_clamped_to_horizon():
    # debug_dset_init feeds goal-length gt_actions; the plan must not exceed
    # the configured horizon — the near-term prefix is kept.
    planner = make_gd()
    warm = torch.arange(6, dtype=torch.float32)[None, :, None].expand(1, 6, 2)
    actions = planner.init_actions(1, warm)
    assert actions.shape == (1, 4, 2)
    assert torch.equal(actions, warm[:, :4])


def test_cem_warm_start_is_clamped_to_horizon():
    planner = CEMPlanner(
        horizon_fs_actions=3,
        topk=5,
        num_samples=40,
        var_scale=1.0,
        opt_steps=20,
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )
    warm = torch.arange(5, dtype=torch.float32)[None, :, None].expand(1, 5, 2)
    mu, sigma = planner.init_mu_sigma(1, warm)
    assert mu.shape == (1, 3, 2) and sigma.shape == (1, 3, 2)
    assert torch.equal(mu, warm[:, :3])


def test_gd_zero_init_is_the_env_noop():
    """sample_type=zero seeds with normalize(0_env) = action_spec.fs_noop, matching
    the legacy zeros -> normalize -> flatten path bitwise."""
    from jepa_agent.agents.action_space import ActionSpaceSpec

    action_spec = ActionSpaceSpec(
        frameskip=1,
        env_action_dim=2,
        action_mean=np.array([0.5, -0.25], dtype=np.float32),
        action_std=np.ones(2, dtype=np.float32),
    )
    planner = make_gd(sample_type="zero", action_spec=action_spec)
    actions = planner.init_actions(2)
    assert actions.shape == (2, 4, 2)
    assert torch.all(actions == action_spec.fs_noop)
    assert not torch.all(action_spec.fs_noop == 0)


def test_gd_rejects_multi_frame_context_and_non_obs_goals():
    planner = make_gd()
    goal = ObsGoal(make_obs([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="single frame"):
        planner.plan(make_context([[0.0, 0.0]], k_frames=2), goal)
    with pytest.raises(TypeError, match="ObsGoal"):
        planner.plan(make_context([[0.0, 0.0]]), TextGoal("push the block"))


def test_gd_per_replan_logging_prefix():
    planner = make_gd(opt_steps=1)
    planner.logging_suffix = "_s3"
    planner.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[1.0, 0.0]])), step=2)
    assert planner.logging_prefix == "plan_2_s3"


def test_cem_converges_to_goal():
    torch.manual_seed(0)
    starts = [[0.0, 0.0]]
    goals = [[0.8, -0.4]]
    planner = CEMPlanner(
        horizon_fs_actions=3,
        topk=5,
        num_samples=40,
        var_scale=1.0,
        opt_steps=20,
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )
    assert isinstance(planner, BasePlanner)
    actions, action_len = planner.plan(make_context(starts), ObsGoal(make_obs(goals)))
    assert actions.shape == (1, 3, 2)
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.3)


def test_planners_freeze_the_world_model():
    planner = make_gd()
    assert not planner.wm.training
    assert all(not p.requires_grad for p in planner.wm.parameters())


def make_cem(**overrides):
    kwargs = dict(
        horizon_fs_actions=3,
        topk=5,
        num_samples=40,
        var_scale=1.0,
        opt_steps=20,
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )
    kwargs.update(overrides)
    return CEMPlanner(**kwargs)


@pytest.mark.parametrize("factory", [make_gd, make_cem])
def test_planner_rejects_invalid_precision(factory):
    with pytest.raises(ValueError, match="precision"):
        factory(precision="fp16")


@pytest.mark.parametrize("factory", [make_gd, make_cem])
def test_planner_bf16_off_cuda_warns_once_and_still_runs(factory, caplog):
    """precision='bf16' has no CUDA to autocast on in this test process — it must
    warn (not silently no-op forever unnoticed) and still plan correctly in fp32."""
    torch.manual_seed(0)
    planner = factory(precision="bf16")
    with caplog.at_level("WARNING"):
        actions, action_len = planner.plan(
            make_context([[0.0, 0.0]]), ObsGoal(make_obs([[0.5, 0.0]]))
        )
    assert any("bf16 has no effect off-CUDA" in r.message for r in caplog.records)
    assert np.all(action_len == np.inf)
    assert actions.shape[0] == 1


def test_gd_bf16_still_converges_to_goal():
    """Same scenario as test_gd_converges_to_goal, precision='bf16' — off-CUDA this
    is a no-op fallback to fp32, so the result must match exactly."""
    torch.manual_seed(0)
    starts = [[0.0, 0.0], [0.5, -0.5]]
    goals = [[1.0, 0.0], [0.0, 1.0]]
    planner = make_gd(precision="bf16")
    actions, action_len = planner.plan(make_context(starts), ObsGoal(make_obs(goals)))
    assert actions.shape == (2, 4, 2)
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.detach().sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.1)


def test_cem_bf16_still_converges_to_goal():
    """Same scenario as test_cem_converges_to_goal, precision='bf16'."""
    torch.manual_seed(0)
    starts = [[0.0, 0.0]]
    goals = [[0.8, -0.4]]
    planner = make_cem(precision="bf16")
    actions, action_len = planner.plan(make_context(starts), ObsGoal(make_obs(goals)))
    assert actions.shape == (1, 3, 2)
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.3)

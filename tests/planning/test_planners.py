"""Flat planners behind BasePlanner: pure optimizers over one
plan — Context/Goal in, actions out; no loop, no env, no evaluator."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402
from torch import nn  # noqa: E402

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


def test_compile_leaves_the_shared_world_model_alone(monkeypatch):
    """Compiling for one planner must not change the world model itself.

    `torch.compile` returns a wrapper around the predictor. Assigning that
    wrapper onto `wm.predictor` would change a model the caller may hand to
    another planner, and that planner would then run compiled while its own
    setting said otherwise -- silently erasing the difference this option
    exists to measure. So the wrapper lives on the planner.

    The compile call itself is stubbed: whether torch.compile works is
    PyTorch's business, and what needs guarding here is where the result is
    kept.
    """
    wm = ph.LinearWorldModel()
    wm.predictor = nn.Linear(2, 2)
    eager = wm.predictor
    marker = nn.Linear(2, 2)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: marker)

    planner = make_gd(wm=wm, compile=True)

    assert planner.predictor is marker, "the planner must hold its own compiled predictor"
    assert wm.predictor is eager, "the shared world model must be untouched"


def test_a_planner_that_did_not_ask_for_compile_runs_eager(monkeypatch):
    """The leak this guards against: two planners, one world model, one asked
    for compile and the other did not. The second must still run eager."""
    wm = ph.LinearWorldModel()
    wm.predictor = nn.Linear(2, 2)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: nn.Linear(2, 2))

    compiled = make_gd(wm=wm, compile=True)
    plain = CEMPlanner(  # same world model, no compile requested
        horizon_fs_actions=3,
        topk=5,
        num_samples=8,
        var_scale=1.0,
        opt_steps=1,
        wm=wm,
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )

    assert compiled.predictor is not None
    assert plain.predictor is None, "a planner that did not ask for compile must hold none"
    assert not plain.compile


def test_the_planner_hands_its_own_predictor_to_every_rollout(monkeypatch):
    """Owning the compiled predictor is only half of it; it has to arrive.

    If the planner kept the wrapper but rolled out without passing it, the
    world model would quietly use its own eager predictor and `compile=True`
    would be a no-op that still reported itself as enabled.
    """
    wm = ph.LinearWorldModel()
    wm.predictor = nn.Linear(2, 2)
    marker = nn.Linear(2, 2)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: marker)

    planner = make_gd(wm=wm, compile=True, opt_steps=1)
    planner.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[1.0, 0.0]])))

    assert wm.seen_predictor is marker

    plain = make_gd(opt_steps=1)
    plain.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[1.0, 0.0]])))
    assert plain.wm.seen_predictor is None, "an uncompiled planner passes no predictor"


def _planner_for_hoist(kind):
    common = dict(
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
        horizon_fs_actions=3,
        opt_steps=3,
    )
    if kind == "cem":
        return CEMPlanner(topk=2, num_samples=8, var_scale=1.0, **common)
    return GDPlanner(action_noise=0.0, sample_type="randn", lr=0.2, **common)


@pytest.mark.parametrize("kind", ["cem", "gd"])
def test_planner_encodes_the_start_once_per_plan(kind, monkeypatch):
    """The point of the hoist: one encode of the start per plan, not one per
    candidate per round. Counts calls rather than timing, so it holds anywhere."""
    planner = _planner_for_hoist(kind)
    calls = {"n": 0}
    real_encode = planner.wm.encode

    def counting_encode(obs):
        calls["n"] += 1
        return real_encode(obs)

    monkeypatch.setattr(planner.wm, "encode", counting_encode)
    planner.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[0.5, 0.5]])))

    # exactly two: the starting frames and the goal
    assert calls["n"] == 2, f"expected 2 encodes per plan, saw {calls['n']}"


@pytest.mark.parametrize("kind", ["cem", "gd"])
def test_planner_re_encodes_on_the_next_plan(kind, monkeypatch):
    """A latent cached beyond its plan would make every replan after the first
    start from a stale frame.

    Counts encodes across two plans. Comparing the two plans would prove
    nothing: the search samples fresh actions each call, so the plans differ
    whether or not the latent went stale.
    """
    planner = _planner_for_hoist(kind)
    seen = []
    real_encode = planner.wm.encode

    def recording_encode(obs):
        z = real_encode(obs)
        seen.append(z)
        return z

    monkeypatch.setattr(planner.wm, "encode", recording_encode)
    goal = ObsGoal(make_obs([[0.5, 0.5]]))
    planner.plan(make_context([[0.0, 0.0]]), goal)
    planner.plan(make_context([[-0.6, 0.3]]), goal)

    # Two encodes per plan, in order: goal, then start. Both plans share a goal,
    # so seen[0] == seen[2]; the starts differ, so seen[1] must differ from seen[3].
    assert len(seen) == 4, f"expected 4 encodes over two plans, saw {len(seen)}"
    assert torch.allclose(seen[0], seen[2]), "goal encode order changed; fix the indices below"
    assert not torch.allclose(seen[1], seen[3]), "second plan reused the first plan's start latent"


@pytest.mark.parametrize("kind", ["cem", "gd"])
def test_planner_repeats_the_latent_on_the_batch_axis(kind, monkeypatch):
    """Intercept what the planner actually hands the rollout.

    Checking a copied einops expression proves nothing about the planner; this
    fails if the planner ever repeats time or patches instead of candidates.
    """
    planner = _planner_for_hoist(kind)
    captured: dict[str, Any] = {}
    real_rollout = planner.wm.rollout_from_z

    def capturing_rollout(z, act, predictor=None):
        captured.setdefault("z", z)
        return real_rollout(z=z, act=act, predictor=predictor)

    monkeypatch.setattr(planner.wm, "rollout_from_z", capturing_rollout)
    ctx = make_context([[0.0, 0.0]])
    with torch.no_grad():
        z_start = planner.wm.encode(planner.preprocessor.transform_obs(planner._context_obs(ctx)))
    planner.plan(ctx, ObsGoal(make_obs([[0.5, 0.5]])))

    z_seen = captured["z"]
    expected_batch = planner.num_samples if kind == "cem" else z_start.shape[0]
    assert z_seen.shape == (expected_batch, *z_start.shape[1:]), (
        f"latent handed to the rollout is {tuple(z_seen.shape)}, "
        f"expected batch {expected_batch} with time/patch dims {tuple(z_start.shape[1:])}"
    )
    for i in range(expected_batch):
        assert torch.allclose(z_seen[i], z_start[0], atol=1e-6)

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


@pytest.mark.parametrize("factory", [make_gd, make_cem])
def test_bf16_full_off_cuda_warns_and_stays_fp32(factory, caplog):
    """The full cast must NOT cast inputs when it did not cast the model.

    Gating the input cast on the precision STRING instead of on whether the model
    was actually cast is the "Input type (float) and bias type (BFloat16)" crash:
    off CUDA the model stays fp32 while the inputs would go bf16. This asserts the
    planner takes the fp32 path whole.
    """
    torch.manual_seed(0)
    planner = factory(precision="bf16-full")
    assert planner.precision == "bf16-full"
    assert planner._full_bf16 is False, "off CUDA nothing may be cast"
    assert next(planner.wm.parameters()).dtype is torch.float32
    with caplog.at_level("WARNING"):
        actions, action_len = planner.plan(
            make_context([[0.0, 0.0]]), ObsGoal(make_obs([[0.5, 0.0]]))
        )
    assert any("has no effect off-CUDA" in r.message for r in caplog.records)
    assert torch.isfinite(actions).all()
    assert np.all(action_len == np.inf)


def test_cast_in_leaves_non_float_tensors_alone():
    """_cast_in must touch floating tensors only: a dict here can carry integer
    indices or boolean masks, and casting those corrupts them."""
    planner = make_cem(precision="fp32")
    planner._full_bf16 = True  # force the branch without needing CUDA
    out = planner._cast_in(
        {
            "f": torch.ones(2, dtype=torch.float32),
            "i": torch.ones(2, dtype=torch.int64),
            "b": torch.ones(2, dtype=torch.bool),
        }
    )
    assert out["f"].dtype is torch.bfloat16
    assert out["i"].dtype is torch.int64
    assert out["b"].dtype is torch.bool


def test_planner_rejects_unknown_precision_including_near_misses():
    for bad in ("fp16", "bf16_full", "bfloat16"):
        with pytest.raises(ValueError, match="precision"):
            make_cem(precision=bad)


class _MatmulWorldModel(ph.LinearWorldModel):
    """LinearWorldModel with a matmul on the end of the rollout.

    The stub's ``rollout_from_z`` (which ``rollout`` also calls) is ``cumsum`` and
    ``cat``, neither of which autocast converts, so under ``precision='bf16'`` it
    keeps returning fp32 and a test asserting bf16 would pass by never producing a
    bf16 tensor at all. Ending on a matmul with the identity leaves the dynamics
    untouched and gives autocast an operation it actually acts on.
    """

    def rollout_from_z(self, z, act, predictor=None):
        traj = super().rollout_from_z(z, act, predictor=predictor)
        eye = torch.eye(traj.shape[-1], device=traj.device, dtype=traj.dtype)
        return traj @ eye


@pytest.mark.gpu
@pytest.mark.parametrize("factory,is_gd", [(make_gd, True), (make_cem, False)], ids=["gd", "cem"])
def test_bf16_autocasts_the_rollout_but_not_the_objective_on_cuda(factory, is_gd, monkeypatch):
    """The one thing precision='bf16' changes, checked where it can actually happen.

    The CPU tests only reach the off-CUDA fallback, so they exercise the warning
    and not the feature. On CUDA this asserts the split the change is built
    around: the rollout runs in bf16, the objective still receives fp32, the
    actions come back finite, and GD's gradients are finite and not all zero --
    a bf16 gradient that silently flushed to zero would still "converge" by
    standing still.
    """
    if not torch.cuda.is_available():  # pragma: no cover - guarded by the gpu marker
        pytest.skip("needs CUDA")
    torch.manual_seed(0)
    wm = _MatmulWorldModel().cuda()

    seen = {}
    inner_rollout = wm.rollout_from_z

    def spy_rollout(z, act, predictor=None):
        out = inner_rollout(z=z, act=act, predictor=predictor)
        seen["rollout_dtype"] = out.dtype
        return out

    # monkeypatch rather than a bare attribute assignment: mypy rejects assigning
    # to a method, and this undoes itself at the end of the test.
    monkeypatch.setattr(wm, "rollout_from_z", spy_rollout)

    inner_objective = create_objective_fn(alpha=1.0, base=1.0, mode="last")

    def spy_objective(z_obses, z_goal, step=None):
        seen["objective_dtypes"] = {k: v.dtype for k, v in z_obses.items() if v is not None}
        return inner_objective(z_obses, z_goal, step=step)

    planner = factory(precision="bf16", wm=wm, objective_fn=spy_objective)
    assert planner.precision == "bf16"

    actions, action_len = planner.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[0.6, -0.3]])))

    assert seen["rollout_dtype"] is torch.bfloat16, "autocast did not reach the rollout"
    assert seen["objective_dtypes"], "the objective was never called"
    assert all(d is torch.float32 for d in seen["objective_dtypes"].values()), (
        f"objective saw non-fp32 latents: {seen['objective_dtypes']}"
    )
    assert torch.isfinite(actions).all()
    assert np.all(action_len == np.inf)

    if is_gd:
        assert actions.grad is not None, "no gradient reached the actions"
        assert torch.isfinite(actions.grad).all(), "bf16 rollout produced a non-finite gradient"
        assert actions.grad.abs().sum() > 0, "gradient flushed to zero under bf16"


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


@pytest.mark.gpu
@pytest.mark.parametrize("factory,is_gd", [(make_gd, True), (make_cem, False)], ids=["gd", "cem"])
def test_bf16_full_casts_the_model_but_keeps_the_objective_and_leaf_fp32(
    factory, is_gd, monkeypatch
):
    """What precision='bf16-full' actually does, asserted where it can happen.

    Every other bf16-full test runs off CUDA, where the feature is deliberately
    inert -- one of them even forces ``_full_bf16`` by hand to reach the branch.
    So until this test the CUDA behaviour of the whole-model cast was never
    checked: that the parameters really are cast, that the rollout runs in bf16,
    and, the claim the write-up leans on, that the optimised action tensor stays
    an fp32 leaf so Adam's moments and the update are not silently bf16.

    SCOPE. This runs against the stand-in world model, so it establishes the
    planner-side dtype boundaries and nothing else. It says nothing about
    checkpoint-specific buffers, operations with no bf16 kernel, or the real
    model's numerical behaviour -- those show up only in an end-to-end
    real-model planning run.
    """
    if not torch.cuda.is_available():  # pragma: no cover - guarded by the gpu marker
        pytest.skip("needs CUDA")
    torch.manual_seed(0)
    wm = _MatmulWorldModel().cuda()

    # EVERY call is recorded, not just the last. The gradient planner runs 100
    # optimisation steps, so a spy that overwrites would let a run that used the
    # wrong dtype on 99 of them pass on the strength of the final call.
    seen: dict[str, list] = {"act_in": [], "z_in": [], "rollout": [], "objective": [], "goal": []}

    inner_objective = create_objective_fn(alpha=1.0, base=1.0, mode="last")

    def _dtypes(x):
        if isinstance(x, dict):
            return {k: v.dtype for k, v in x.items() if v is not None}
        return {"_": x.dtype}

    def spy_objective(z_obses, z_goal, step=None):
        seen["objective"].append(_dtypes(z_obses))
        # the GOAL side too: checking only the rollout latents would pass while
        # the objective compared them against a bf16 goal.
        seen["goal"].append(_dtypes(z_goal))
        return inner_objective(z_obses, z_goal, step=step)

    planner = factory(precision="bf16-full", wm=wm, objective_fn=spy_objective)
    assert planner.precision == "bf16-full"
    assert planner._full_bf16 is True, "the cast did not engage on CUDA"
    # The planner casts its own copy; the model it was handed -- shared with
    # reporting and adaptation -- must stay fp32.
    assert planner.wm is not wm, "bf16-full must plan with a private copy"
    assert all(p.dtype is torch.float32 for p in wm.parameters()), "the shared model was cast"

    # spy on the copy the planner actually rolls out with
    inner_rollout = planner.wm.rollout_from_z

    def spy_rollout(z, act, predictor=None):
        seen["act_in"].append(act.dtype)
        seen["z_in"].append(z.dtype)
        out = inner_rollout(z=z, act=act, predictor=predictor)
        seen["rollout"].append(out.dtype)
        return out

    monkeypatch.setattr(planner.wm, "rollout_from_z", spy_rollout)
    params = list(planner.wm.parameters())
    # without this the dtype check below is vacuously true for a parameterless model
    assert params, "the stand-in has no parameters, so the cast assertion proves nothing"
    assert all(p.dtype is torch.bfloat16 for p in params), (
        "bf16-full left model parameters in fp32 -- nothing would be saved"
    )

    # Capture the optimiser so the fp32-leaf claim is checked against the tensor
    # Adam actually registered, not inferred from the one plan() hands back.
    opt_seen: dict = {}
    if is_gd:
        inner_get_opt = planner.get_action_optimizer

        def spy_get_opt(act):
            opt = inner_get_opt(act)
            opt_seen["optimizer"] = opt
            opt_seen["params"] = [p for g in opt.param_groups for p in g["params"]]
            return opt

        monkeypatch.setattr(planner, "get_action_optimizer", spy_get_opt)

    actions, action_len = planner.plan(make_context([[0.0, 0.0]]), ObsGoal(make_obs([[0.6, -0.3]])))

    assert seen["rollout"], "the rollout was never called"
    assert seen["objective"], "the objective was never called"
    assert all(d is torch.bfloat16 for d in seen["rollout"]), (
        f"the cast did not reach every rollout: {set(seen['rollout'])}"
    )
    assert all(d is torch.bfloat16 for d in seen["act_in"]), (
        f"actions entered a rollout in fp32: {set(seen['act_in'])}"
    )
    # the start latent is encoded once per plan, outside the rollout; under the
    # full cast it must still reach the rollout in bf16
    assert all(d is torch.bfloat16 for d in seen["z_in"]), (
        f"the start latent entered a rollout in fp32: {set(seen['z_in'])}"
    )
    for call in seen["objective"]:
        assert call, "an objective call recorded no latents, so it proves nothing"
        assert all(d is torch.float32 for d in call.values()), (
            f"objective saw non-fp32 latents: {call}"
        )
    for call in seen["goal"]:
        assert call, "an objective call recorded no goal, so it proves nothing"
        assert all(d is torch.float32 for d in call.values()), (
            f"objective saw a non-fp32 goal: {call}"
        )
    assert torch.isfinite(actions).all()
    assert np.all(action_len == np.inf)

    if is_gd:
        # The leaf must NOT follow the model into bf16: a bf16 leaf puts Adam's
        # moments and the parameter update in bf16 for no memory saving, since
        # the action tensor is tiny beside the rollout activations.
        assert actions.is_leaf, "the returned action tensor is not the optimised leaf"
        assert actions.dtype is torch.float32, "the optimised action leaf was cast to bf16"
        registered = opt_seen["params"]
        assert len(registered) == 1 and registered[0] is actions, (
            "Adam was given a different tensor than the one plan() returned"
        )
        state = opt_seen["optimizer"].state[registered[0]]
        assert state, "Adam never took a step, so its state proves nothing"
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key].dtype is torch.float32, (
                f"Adam's {key} is {state[key].dtype}, not fp32"
            )
        assert actions.grad is not None, "no gradient reached the actions"
        assert actions.grad.dtype is torch.float32, "gradient on the leaf is not fp32"
        assert torch.isfinite(actions.grad).all(), "the full cast produced a non-finite gradient"
        assert actions.grad.abs().sum() > 0, "gradient flushed to zero under the full cast"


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
    monkeypatch.setattr(wm, "predictor", nn.Linear(2, 2), raising=False)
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
    monkeypatch.setattr(wm, "predictor", nn.Linear(2, 2), raising=False)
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
    monkeypatch.setattr(wm, "predictor", nn.Linear(2, 2), raising=False)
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


@pytest.mark.gpu
@pytest.mark.parametrize("factory", [make_gd, make_cem], ids=["gd", "cem"])
def test_bf16_full_refreshes_its_copy_from_the_shared_model_each_plan(factory):
    """The private bf16 copy must follow the shared model.

    Test-time adaptation changes the shared model between plans. A copy taken once
    at construction would plan with stale weights and silently ignore adaptation,
    so each plan() copies the current weights in -- into the same tensors, which a
    compiled predictor keeps tracing.
    """
    if not torch.cuda.is_available():  # pragma: no cover - guarded by the gpu marker
        pytest.skip("needs CUDA")
    wm = _MatmulWorldModel().cuda()
    planner = factory(precision="bf16-full", wm=wm, opt_steps=1)
    copy_param = planner.wm.dummy
    goal = ObsGoal(make_obs([[0.6, -0.3]]))

    planner.plan(make_context([[0.0, 0.0]]), goal)
    with torch.no_grad():
        wm.dummy.add_(1.5)  # what an adaptation step does to the shared model
    planner.plan(make_context([[0.0, 0.0]]), goal)

    assert planner.wm.dummy is copy_param, "the refresh replaced the copy's tensors"
    assert planner.wm.dummy.dtype is torch.bfloat16
    assert torch.equal(planner.wm.dummy, wm.dummy.to(torch.bfloat16)), "the copy is stale"
    assert wm.dummy.dtype is torch.float32, "the shared model was cast"


@pytest.mark.parametrize("kind", ["gd", "cem"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("low", [0, -1])
def test_all_scored_and_returned_actions_obey_bounds(kind, warm, low, monkeypatch):
    from jepa_agent.agents.action_space import ActionSpaceSpec

    spec = ActionSpaceSpec(1, 2, np.zeros(2), np.ones(2), np.array([low, -1]), np.ones(2))
    wm = ph.LinearWorldModel()
    original = wm.rollout_from_z
    scored = []

    def checked(*args, **kwargs):
        action = kwargs["act"]
        assert torch.all(action >= torch.tensor([low, -1]))
        assert torch.all(action <= 1)
        scored.append(action.detach().clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(wm, "rollout_from_z", checked)
    if kind == "gd":
        planner = make_gd(wm=wm, action_spec=spec, action_noise=10, opt_steps=3)
    else:
        planner = CEMPlanner(
            horizon_fs_actions=4,
            topk=3,
            num_samples=10,
            var_scale=10,
            opt_steps=3,
            wm=wm,
            objective_fn=create_objective_fn(alpha=1, base=1, mode="last"),
            preprocessor=ph.make_preprocessor(),
            action_spec=spec,
        )
    initial = torch.full((1, 7, 2), -10.0) if warm else None
    actions, _ = planner.plan(
        make_context([[0, 0]]), ObsGoal(make_obs([[1, 1]])), warm_start=initial
    )
    assert scored
    assert torch.all(actions >= torch.tensor([low, -1])) and torch.all(actions <= 1)

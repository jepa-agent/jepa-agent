"""Explicit action bounds: default no-op, non-binding identity, and bounded planning on CPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402
from test_planners import make_context, make_obs  # noqa: E402

from jepa_agent.agents.action_space import ActionSpaceSpec  # noqa: E402
from jepa_agent.agents.base import ObsGoal  # noqa: E402
from jepa_agent.planning.objectives import create_objective_fn  # noqa: E402
from jepa_agent.planning.planners.cem import CEMPlanner  # noqa: E402
from jepa_agent.planning.planners.gd import GDPlanner  # noqa: E402


def make_planner(kind, **overrides):
    cls = CEMPlanner if kind == "cem" else GDPlanner
    kwargs: dict = (
        dict(topk=3, num_samples=12, var_scale=2.0)
        if kind == "cem"
        else dict(action_noise=0.1, sample_type="randn", lr=0.2)
    )
    kwargs.update(
        horizon_fs_actions=3,
        opt_steps=3,
        wm=ph.LinearWorldModel(),
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        action_spec=ph.make_action_spec(),
    )
    kwargs.update(overrides)
    return cls(**kwargs)


def _plan(planner, warm):
    return planner.plan(
        make_context([[0.0, 0.0], [0.5, -0.5]]),
        ObsGoal(make_obs([[8.0, -8.0], [-5.0, 6.0]])),
        warm_start=torch.full((2, 1, 2), 3.0) if warm else None,
    )[0]


@pytest.mark.parametrize("kind", ["cem", "gd"])
def test_default_bounds_are_a_no_op(kind):
    # Reference parity: with both keys null the helper returns its input object,
    # so the default planning path performs no extra arithmetic at all.
    planner = make_planner(kind, raw_action_low=None, raw_action_high=None)
    assert planner.action_bounds is None
    actions = torch.randn(2, 3, 2)
    assert planner._clamp_actions(actions) is actions


@pytest.mark.parametrize("kind", ["cem", "gd"])
@pytest.mark.parametrize("warm", [False, True])
def test_non_binding_bounds_leave_plans_unchanged(kind, warm):
    # Platform-independent: the same seed in the same process, unbounded vs a box
    # that never binds, must give identical plans.
    torch.manual_seed(1729)
    unbounded = _plan(make_planner(kind, raw_action_low=None, raw_action_high=None), warm)
    torch.manual_seed(1729)
    wide = _plan(make_planner(kind, raw_action_low=[-1e6, -1e6], raw_action_high=[1e6, 1e6]), warm)
    assert torch.equal(unbounded, wide)


@pytest.mark.parametrize("kind", ["cem", "gd"])
@pytest.mark.parametrize("opt_steps", [0, 3])
def test_bounded_rollouts_and_plan(kind, opt_steps):
    torch.manual_seed(1729)
    planner = make_planner(
        kind, raw_action_low=[-0.2, 0.1], raw_action_high=[0.3, 0.4], opt_steps=opt_steps
    )
    seen = []
    original = planner.wm.rollout_from_z

    def record(z, act, predictor=None):
        seen.append(act.detach().clone())
        return original(z, act, predictor=predictor)

    planner.wm.rollout_from_z = record
    # The retained optimizer parameter must be projected in place, including
    # the final update and Gaussian noise, not just the returned plan.
    parameters = []
    if kind == "gd":
        original_optimizer = planner.get_action_optimizer

        def optimizer(actions):
            parameters.append(actions)
            return original_optimizer(actions)

        planner.get_action_optimizer = optimizer
    actions, _ = planner.plan(
        make_context([[0.0, 0.0], [0.5, -0.5]]),
        ObsGoal(make_obs([[80.0, -80.0], [-50.0, 60.0]])),
        warm_start=torch.full((2, 1, 2), 30.0),
    )
    assert len(seen) == opt_steps * (2 if kind == "cem" else 1)
    for value in [*seen, actions, *parameters]:
        assert (value >= torch.tensor([-0.2, 0.1])).all()
        assert (value <= torch.tensor([0.3, 0.4])).all()


def test_raw_conversion_frameskip_and_log(caplog):
    spec = ActionSpaceSpec(3, 2, np.array([2.0, -3.0]), np.array([2.0, 4.0]))
    with caplog.at_level("INFO"):
        planner = make_planner(
            "cem", action_spec=spec, raw_action_low=[-2.0, 1.0], raw_action_high=[4.0, 9.0]
        )
    low, high = planner.action_bounds
    assert torch.equal(low, torch.tensor([-2.0, 1.0] * 3))
    assert torch.equal(high, torch.tensor([1.0, 3.0] * 3))
    assert "raw=[-2.0, 1.0]..[4.0, 9.0]; model=" in caplog.text
    caplog.clear()
    with caplog.at_level("INFO"):
        planner = make_planner("gd")
    assert "unbounded (reference parity)" in caplog.text
    x = torch.randn(2, 3, 2)
    assert planner._clamp_actions(x) is x


@pytest.mark.parametrize(
    "low, high, message",
    [
        (None, [1, 1], "both"),
        ([-1, -1], None, "both"),
        ([-1], [1, 1], "length 2"),
        ([-1, -1], [1], "length 2"),
        ([[-1, -1]], [1, 1], "1-D"),
        ([-1, 1], [1, 1], "strictly less"),
        ([2, -1], [1, 1], "strictly less"),
        ([float("nan"), -1], [1, 1], "finite"),
        ([-1, -1], [float("inf"), 1], "finite"),
        (["bad", -1], [1, 1], "numeric"),
    ],
)
def test_invalid_bounds(low, high, message):
    with pytest.raises(ValueError, match=message):
        make_planner("gd", raw_action_low=low, raw_action_high=high)


@pytest.mark.parametrize("std", [[0, 1], [-1, 1], [float("inf"), 1]])
def test_invalid_normalization(std):
    with pytest.raises(ValueError, match="action_std"):
        make_planner(
            "cem",
            action_spec=ActionSpaceSpec(1, 2, np.zeros(2), np.array(std)),
            raw_action_low=[-1, -1],
            raw_action_high=[1, 1],
        )

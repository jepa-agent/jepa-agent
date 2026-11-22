"""Pure CPU scoring tests: no MuJoCo construction, rendering, or data."""

from types import SimpleNamespace

import numpy as np
import pytest

from jepa_agent.envs.pointmaze import wrapper


@pytest.fixture
def make_env(monkeypatch):
    monkeypatch.setattr(
        wrapper,
        "PointMazeEnv",
        lambda **kwargs: SimpleNamespace(
            action_dim=2,
            action_low=np.array([-1, -1]),
            action_high=np.ones(2),
            **{**kwargs, "success_radius": kwargs["success_radius"] or 0.5 * kwargs["maze_scale"]},
        ),
    )
    return wrapper.PointMazeAgentEnv


@pytest.mark.parametrize("view", ["topdown", "egocentric"])
def test_none_preserves_position_success(make_env, view):
    env = make_env(view=view)
    goal = np.zeros(7 if view == "egocentric" else 4)
    for distance in (0, 0.49, 0.5, 0.51):
        state = goal.copy()
        state[0] = distance
        if view == "egocentric":
            state[4] = np.pi
        result = env.evaluate(state, goal)
        assert result.success == (distance < wrapper.SUCCESS_DIST)
        assert result.metrics["state_dist"] == np.linalg.norm(state - goal)
        if view == "topdown":
            assert set(result.metrics) == {"state_dist"}
        else:
            assert result.metrics["heading_error"] == pytest.approx(np.pi)
            assert result.metrics["pose_success_30deg"] == 0
            assert result.metrics["position_success"] == float(distance < wrapper.SUCCESS_DIST)


@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
@pytest.mark.parametrize(
    "heading,goal_heading,distance,expected",
    [
        (180, 0, 0, False),
        (0, 0, 0, True),
        (179, -179, 0, True),
        (-179, 179, 0, True),
        (0, 0, 0.5, False),
        (31, 0, 0, False),
    ],
)
def test_pose_success(make_env, action_mode, heading, goal_heading, distance, expected):
    env = make_env(view="egocentric", action_mode=action_mode, success_heading_tol=np.pi / 6)
    state = np.array([distance, 0, 0, 0, np.deg2rad(heading), 0, 0])
    goal = np.array([0, 0, 0, 0, np.deg2rad(goal_heading), 0, 0])
    result = env.evaluate(state, goal)
    assert result.success == expected
    assert result.metrics["pose_success_30deg"] == float(expected)
    if abs(heading - goal_heading) == 358:
        assert result.metrics["heading_error"] == pytest.approx(np.deg2rad(2))


def test_tolerance_is_inclusive(make_env):
    env = make_env(view="egocentric", success_heading_tol=0.5)
    assert env.evaluate(np.array([0, 0, 0, 0, 0.5]), np.zeros(5)).success


@pytest.mark.parametrize("tol", [-1, np.nan, np.inf])
def test_invalid_tolerance(make_env, tol):
    with pytest.raises(ValueError, match="nonnegative and finite"):
        make_env(view="egocentric", success_heading_tol=tol)


def test_topdown_rejects_heading_tolerance(make_env):
    with pytest.raises(ValueError, match="requires view=egocentric"):
        make_env(success_heading_tol=0)


def test_scaled_success_and_strict_metric(make_env):
    env = make_env(view="egocentric", maze_scale=2)
    state = np.array([0.75, 0, 0, 0, 0, 1, 0])
    result = env.evaluate(state, np.array([0, 0, 0, 0, 0, 1, 0]))
    assert result.success
    assert result.metrics["strict_position_success"] == 0
    assert result.metrics["pose_success_30deg"] == 1

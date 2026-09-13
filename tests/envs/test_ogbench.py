"""OGBench point-maze env: pure state-layer tests plus sim-backed env-tier checks.

The 9-dim state layout and success criterion are simulator-free (numpy only), so
those run everywhere. Sim-backed tests need the ``envs-ogbench`` extra AND an
EGL-capable node; they skip when either is missing.
"""

import numpy as np
import pytest

from jepa_agent.envs.ogbench import state as og

TASK = "ogbench_point_maze"


def make_state(xy, goal):
    """A valid 9-dim point-maze state for the given raw agent/goal xy."""
    t = og.TASKS[TASK]
    xy, goal = np.asarray(xy, float), np.asarray(goal, float)
    rel = xy - goal
    v = np.zeros(t.state_dim)
    v[t.layout["xy"]] = xy / og.OBS_SCALE
    v[t.layout["goal"]] = goal / og.OBS_SCALE
    v[t.layout["xy_to_goal"]] = rel / og.OBS_SCALE
    v[t.layout["dist"]] = np.linalg.norm(rel) / og.OBS_SCALE
    return v


class TestSuccessCriterion:
    def test_goal_tol_boundary(self):
        t = og.TASKS[TASK]
        near = make_state([0.9, 0.0], [0.0, 0.0])  # dist 0.9 <= goal_tol 1.0
        assert t.eval(near, near).success
        far = make_state([1.1, 0.0], [0.0, 0.0])
        assert not t.eval(far, far).success

    def test_goal_from_init_is_successful(self):
        t = og.TASKS[TASK]
        init = make_state([5.0, 3.0], [1.0, 1.0])
        assert not t.eval(init, init).success  # scattered start is not a success
        goal = t.goal_from_init(init)
        assert t.eval(goal, goal).success
        np.testing.assert_allclose(goal[t.layout["xy"]], init[t.layout["goal"]])

    def test_state_dist_metric(self):
        t = og.TASKS[TASK]
        cur = make_state([3.0, 4.0], [0.0, 0.0])
        goal = make_state([0.0, 0.0], [0.0, 0.0])  # goal-frame agent sits at origin
        assert t.eval(goal, cur).metrics["state_dist"] == pytest.approx(5.0)


def test_layout_and_dims():
    for name, t in og.TASKS.items():
        if not isinstance(t, og.PointMazeTask):
            continue
        assert t.state_dim == 9, name
        assert t.action_dim == 2, name
        assert set(t.layout) == {"xy", "vel", "goal", "xy_to_goal", "dist"}, name


def test_cube_layout_and_dims():
    t = og.TASKS["ogbench_cube_single"]
    assert isinstance(t, og.CubeTask)
    assert t.state_dim == 41  # qpos(21) + qvel(20)
    assert t.action_dim == 5 and t.proprio_dim == 19 and t.action_repeat == 1
    assert set(t.layout) == {"qpos", "qvel"}


def test_all_tasks_registered():
    from jepa_agent.envs import registration

    for name in og.TASKS:
        assert name in registration._FACTORIES


# ---------------------------------------------------------------------------
# Sim-backed tests: env tier, need ogbench + an EGL-capable node.
# ---------------------------------------------------------------------------

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def maze_env():
    pytest.importorskip("ogbench", exc_type=ImportError)
    from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

    env = OGBenchAgentEnv(task=TASK, image_size=64)
    try:
        env.sample_random_start_state(0)
    except Exception as exc:  # no EGL/GL on this node
        pytest.skip(f"OGBench renderer unavailable: {exc}")
    yield env
    env.close()


@pytest.mark.gpu
@pytest.mark.env
def test_satisfies_protocol(maze_env):
    from jepa_agent.envs.core import AgentEnv

    assert isinstance(maze_env, AgentEnv)


@pytest.mark.gpu
@pytest.mark.env
def test_reset_and_step_shapes(maze_env):
    env = maze_env
    init = env.sample_random_start_state(3)
    goal = env.sample_random_goal_state(3, init)
    assert init.shape == (9,) and goal.shape == (9,)
    obs, state = env.reset(3, init)
    assert obs["visual"].shape == (64, 64, 3) and obs["visual"].dtype == np.uint8
    # restore places the agent and goal from the state
    t = og.TASKS[TASK]
    np.testing.assert_allclose(state[t.layout["xy"]], init[t.layout["xy"]], atol=1e-4)
    np.testing.assert_allclose(state[t.layout["goal"]], init[t.layout["goal"]], atol=1e-4)

    actions = np.zeros((4, env.action_dim), dtype=np.float32)
    env.reset(3, init)
    obses, states = env.step(actions)
    assert obses["visual"].shape == (4, 64, 64, 3)
    assert states.shape == (4, 9)

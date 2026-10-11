"""OGBench envs: pure state-layer tests plus sim-backed env-tier checks.

The state layouts and success criteria are simulator-free (numpy only), so those
run everywhere. Sim-backed tests need the ``envs-ogbench`` extra and a GL backend
(``MUJOCO_GL=osmesa`` headless, ``egl`` on GPU nodes); they skip when either is
missing, like the point-maze tests.
"""

import numpy as np
import pytest
from ogbench_helpers import needs_gl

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
    """Science constants — see docs/envs/ogbench.md; change only together with it."""

    def test_goal_tol_boundary(self):
        t = og.TASKS[TASK]
        goal = make_state([0.0, 0.0], [0.0, 0.0])  # goal-frame agent at the origin
        near = make_state([0.9, 0.0], [0.0, 0.0])  # dist 0.9 <= goal_tol 1.0
        assert t.eval(goal, near).success
        far = make_state([1.1, 0.0], [0.0, 0.0])
        assert not t.eval(goal, far).success

    def test_verdict_follows_bound_goal_not_marker(self):
        """A sub-goal away from the maze marker is judged as the goal; the marker is not."""
        t = og.TASKS[TASK]
        marker = [0.0, 0.0]
        goal = make_state([5.0, 5.0], marker)  # bound goal: agent at (5, 5), marker at the origin
        near_goal = make_state([5.4, 5.0], marker)  # 0.4 from the goal, 7.4 from the marker
        on_marker = make_state([0.5, 0.0], marker)  # on the marker, far from the goal
        assert t.eval(goal, near_goal).success
        assert not t.eval(goal, on_marker).success

    def test_goal_from_init_is_successful(self):
        t = og.TASKS[TASK]
        init = make_state([5.0, 3.0], [1.0, 1.0])
        goal = t.goal_from_init(init)
        assert not t.eval(goal, init).success  # scattered start is not a success
        assert t.eval(goal, goal).success
        np.testing.assert_allclose(goal[t.layout["xy"]], init[t.layout["goal"]])

    def test_state_dist_metric(self):
        t = og.TASKS[TASK]
        cur = make_state([3.0, 4.0], [0.0, 0.0])
        goal = make_state([0.0, 0.0], [0.0, 0.0])  # goal-frame agent sits at origin
        assert t.eval(goal, cur).metrics["state_dist"] == pytest.approx(5.0)

    def test_cube_block_distance_boundary(self):
        t = og.TASKS["ogbench_cube_single"]
        goal = np.zeros(t.state_dim)
        goal[og.CUBE_BLOCK_SLICE] = [0.4, 0.0, 0.02]
        near, far = goal.copy(), goal.copy()
        near[og.CUBE_BLOCK_SLICE] = [0.4 + 0.039, 0.0, 0.02]
        far[og.CUBE_BLOCK_SLICE] = [0.4 + 0.041, 0.0, 0.02]
        assert t.eval(goal, near).success
        assert not t.eval(goal, far).success
        assert t.eval(goal, far).metrics["block_dist"] == pytest.approx(0.041)
        with pytest.raises(NotImplementedError):
            t.goal_from_init(goal)


class TestMeasure:
    """``measure``: the quantity each task's eval thresholds, plus the cube's arm motion."""

    def test_point_maze_goal_distance_is_the_scaled_straight_line(self):
        t = og.TASKS[TASK]
        goal = np.zeros(t.state_dim)
        cur = np.zeros(t.state_dim)
        cur[t.layout["xy"]] = [0.15, 0.2]  # 0.25 raw/OBS_SCALE -> 5.0 raw units
        out = t.measure(goal, cur)
        assert list(out) == ["goal_distance"]
        assert out["goal_distance"] == pytest.approx(t.eval(goal, cur).metrics["state_dist"])
        assert t.eval(goal, cur).success is bool(out["goal_distance"] <= og.POINT_GOAL_TOL)
        batch = np.stack([cur, goal, cur])
        assert out["goal_distance"].shape == ()
        assert t.measure(goal, batch)["goal_distance"].shape == (3,)

    def test_cube_measures_block_and_arm_motion(self):
        t = og.TASKS["ogbench_cube_single"]
        goal = np.zeros(t.state_dim)
        only_arm = np.zeros(t.state_dim)
        only_arm[:6] = 0.3  # the arm moved, the block did not
        only_block = np.zeros(t.state_dim)
        only_block[og.CUBE_BLOCK_SLICE] = [0.0, 0.03, 0.04]
        arm = t.measure(goal, only_arm)
        block = t.measure(goal, only_block)
        assert set(arm) == {"goal_distance", "arm_distance"}
        assert arm["goal_distance"] == 0.0
        assert arm["arm_distance"] == pytest.approx(0.3 * np.sqrt(6))
        assert block["goal_distance"] == pytest.approx(0.05)
        assert block["arm_distance"] == 0.0
        verdict = t.eval(goal, only_block)
        assert block["goal_distance"] == pytest.approx(verdict.metrics["block_dist"])
        assert verdict.success is bool(block["goal_distance"] <= og.CUBE_SUCCESS_DIST)

    def test_measure_is_opt_in_on_the_protocol(self):
        with pytest.raises(NotImplementedError, match="has no measures"):
            og.OGBenchTask.measure(og.TASKS[TASK], np.zeros(9), np.zeros(9))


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
    pytest.importorskip("gymnasium")  # the registry module registers the PushT ids
    from jepa_agent.envs import registration

    for name in og.TASKS:
        assert name in registration._FACTORIES


# ---------------------------------------------------------------------------
# Sim-backed tests: env tier, need ogbench + a GL backend (ogbench_helpers.needs_gl).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def maze_env():
    from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

    env = OGBenchAgentEnv(task=TASK, image_size=64)
    yield env
    env.close()


@needs_gl
@pytest.mark.env
def test_satisfies_protocol(maze_env):
    from jepa_agent.envs.core import AgentEnv

    assert isinstance(maze_env, AgentEnv)


@needs_gl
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


@needs_gl
@pytest.mark.env
def test_restore_is_deterministic(maze_env):
    env = maze_env
    init = env.sample_random_start_state(7)
    actions = np.full((3, env.action_dim), 0.5, dtype=np.float32)
    env.reset(7, init)
    _, first = env.step(actions)
    env.reset(7, init)
    _, second = env.step(actions)
    np.testing.assert_allclose(first, second)


@needs_gl
@pytest.mark.env
def test_make_env_and_sync_vectorization():
    from jepa_agent.envs.registration import make_env
    from jepa_agent.envs.vector import SyncVectorAgentEnv

    venv = SyncVectorAgentEnv([lambda: make_env(TASK, image_size=32) for _ in range(2)])
    starts = venv.sample_random_start_state([1, 2])
    goals = venv.sample_random_goal_state([1, 2], starts)
    obs, states = venv.reset([1, 2], starts)
    assert obs["visual"].shape == (2, 32, 32, 3) and states.shape == (2, 9)
    _obses, states = venv.step(np.zeros((2, 4, 2), dtype=np.float32))
    verdict = venv.evaluate(states, goals)
    assert verdict["success"].shape == (2, 4)
    venv.close()

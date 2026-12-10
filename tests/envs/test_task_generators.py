"""The Reacher and first-person maze task generators."""

import os

import numpy as np
import pytest

pytest.importorskip("mujoco")

from jepa_agent.envs.dmc import reacher_tasks
from jepa_agent.envs.pointmaze import ego_tasks
from jepa_agent.envs.pointmaze.geometry import MazeGeometry
from jepa_agent.planning.tasks import ObsGoal, TaskSpec

pytestmark = pytest.mark.env


@pytest.fixture
def gl_available():
    if os.environ.get("POINTMAZE_RENDER_SMOKE") != "1":
        pytest.skip("opt-in cluster rendering: POINTMAZE_RENDER_SMOKE=1 MUJOCO_GL=egl")


def test_reacher_levels_fill_their_bands():
    levels = reacher_tasks.draw_levels(np.random.default_rng(1042), -2.8, 2.8, n=20)
    assert sorted(levels) == sorted(reacher_tasks.LEVELS)
    for level, (starts, goals) in levels.items():
        lo, hi = reacher_tasks.LEVELS[level]
        assert starts.shape == goals.shape == (20, 4)
        assert not starts[:, 2:].any() and not goals[:, 2:].any()  # at rest
        for start, goal in zip(starts, goals, strict=True):
            assert lo <= reacher_tasks.joint_distance(start, goal) < hi


def test_reacher_levels_repeat_for_a_seed():
    a = reacher_tasks.draw_levels(np.random.default_rng(1042), -2.8, 2.8, n=5)
    b = reacher_tasks.draw_levels(np.random.default_rng(1042), -2.8, 2.8, n=5)
    for level in a:
        np.testing.assert_array_equal(a[level][0], b[level][0])
        np.testing.assert_array_equal(a[level][1], b[level][1])


def test_reacher_joint_distance_takes_the_shoulder_the_short_way():
    start, goal = np.array([3.0, 0.0, 0, 0]), np.array([-3.0, 0.0, 0, 0])
    assert reacher_tasks.joint_distance(start, goal) == pytest.approx(2 * np.pi - 6.0)


def a_geometry() -> MazeGeometry:
    walls = np.ones((4, 4), dtype=bool)
    walls[1:3, 1:3] = False
    return MazeGeometry(walls, scale=2.0)


def test_push_clear_moves_a_point_off_the_wall():
    geometry = a_geometry()
    near_wall = np.array([0.72, 2.0])  # just inside the free space, against the left wall
    assert geometry.clearance(near_wall) < ego_tasks.CLEARANCE
    moved = ego_tasks.push_clear(geometry, near_wall)
    assert geometry.clearance(moved) >= ego_tasks.CLEARANCE
    assert moved[1] == pytest.approx(near_wall[1])  # pushed straight out
    clear = np.array([2.6, 2.6])
    np.testing.assert_array_equal(ego_tasks.push_clear(geometry, clear), clear)


def test_ego_states_double_the_position_and_rest():
    geometry = a_geometry()
    top = np.array([[1.3, 1.3, 0.5, -0.5], [1.0, 1.5, 0.0, 0.0]])
    states = ego_tasks.ego_states(geometry, top, np.random.default_rng(0))
    assert states.shape == (2, 7)
    np.testing.assert_allclose(states[:, :2], 2 * top[:, :2])
    assert not states[:, 2:4].any()
    np.testing.assert_allclose(states[:, 5], np.cos(states[:, 4]))
    np.testing.assert_allclose(states[:, 6], np.sin(states[:, 4]))


def test_reacher_tasks_write_loadable_files(gl_available, tmp_path):
    reacher_tasks.main(["--out", str(tmp_path), "--seeds", "7", "--n", "2", "--render-size", "32"])
    spec = TaskSpec.load(tmp_path / "hard" / "seeds" / "task_spec_s7.npz", "dmc_reacher_hard")
    assert spec.state_0.shape == (2, 4)
    assert isinstance(spec.goal, ObsGoal) and spec.state_g is not None
    assert spec.goal.obs["visual"].shape == (2, 1, 32, 32, 3)
    np.testing.assert_allclose(spec.goal.obs["proprio"][:, 0], spec.state_g, rtol=1e-6)


def test_ego_tasks_convert_a_top_down_file(gl_available, tmp_path):
    states = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 3.0, 0.0, 0.0]])
    goal = ObsGoal({"proprio": states.astype(np.float32)[:, None]})
    TaskSpec(
        env_name="point_maze",
        state_0=states,
        params=[{}, {}],
        state_g=states[::-1].copy(),
        goal=goal,
        goal_H=25,
        gt_actions=None,
    ).save(tmp_path / "top.npz")
    ego_tasks.main(
        [
            "point_maze_ego",
            str(tmp_path / "top.npz"),
            str(tmp_path / "ego.npz"),
            "--level=hard",
            "--seed=3",
        ]
    )
    spec = TaskSpec.load(tmp_path / "ego.npz", "point_maze")
    assert spec.state_0.shape == (2, 7)
    assert isinstance(spec.goal, ObsGoal) and spec.state_g is not None
    np.testing.assert_allclose(spec.state_g[:, :2], 2 * states[::-1, :2], atol=0.5)
    assert spec.goal.obs["visual"].shape[:2] == (2, 1)

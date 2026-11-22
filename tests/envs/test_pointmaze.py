import os

import numpy as np
import pytest

from jepa_agent.envs.pointmaze.wrapper import QPOS_CELL_OFFSET, SUCCESS_DIST, TASK_WALL_MARGIN

pytest.importorskip("mujoco")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.pointmaze import (
    MAZE_SPECS,
    MEDIUM_MAZE,
    U_MAZE,
    PointMazeAgentEnv,
    PointMazeEnv,
    parse_maze,
    point_maze_xml,
)
from jepa_agent.envs.registration import make_env
from jepa_agent.envs.vector import SyncVectorAgentEnv

pytestmark = pytest.mark.env

INIT = np.array([1.0, 1.0, 0.0, 0.0])


def gl_available() -> bool:
    if os.environ.get("POINTMAZE_RENDER_SMOKE") != "1":
        return False
    try:
        env = PointMazeEnv(render_size=16)
        env.prepare_for_render()
        env.set_init_state(INIT)
        env.reset()
        env.close()
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(
    not gl_available(), reason="no GL backend (set MUJOCO_GL=osmesa/egl with GL libs present)"
)

# ---------------------------------------------------------------- physics (no GL)


def test_parse_maze_and_xml_walls():
    arr = parse_maze(U_MAZE)
    assert arr.shape == (5, 5)
    xml = point_maze_xml(U_MAZE)
    assert xml.count('type="box"') == int((arr == 10).sum())


def make_state_env(maze=U_MAZE, **kwargs) -> PointMazeEnv:
    return PointMazeEnv(maze_spec=maze, reward_type="sparse", reset_target=False, **kwargs)


def test_reset_to_state_and_determinism():
    env = make_state_env()
    env.seed(0)
    env.set_init_state(INIT)
    obs, state = env.reset()
    assert np.allclose(state, INIT)
    assert obs["proprio"].shape == (4,)

    env.seed(0)
    env.set_init_state(INIT)
    _, state2 = env.reset()
    assert np.array_equal(state, state2)


def test_actions_move_the_particle_deterministically():
    def run():
        env = make_state_env()
        env.seed(0)
        env.set_init_state(INIT)
        env.reset()
        for _ in range(5):
            _, _, _, info = env.step(np.array([1.0, 0.0]))
        return info["state"]

    s1, s2 = run(), run()
    assert s1[0] > INIT[0] + 0.05  # moved along +x
    assert abs(s1[1] - INIT[1]) < 1e-6  # not along y
    assert np.array_equal(s1, s2)  # physics deterministic


def test_walls_block_the_particle():
    # qpos is relative to the particle body origin at world (1.2, 1.2): from
    # qpos (1, 1) — the U-maze's left arm — the wall face toward +x sits at
    # qpos 1.3 (world 2.5), while the corridor toward +y runs to qpos ~3.2.
    env = make_state_env()
    env.seed(0)
    env.set_init_state(INIT)
    env.reset()
    for _ in range(100):
        _, _, _, info = env.step(np.array([1.0, 0.0]))
    assert 1.1 < info["state"][0] < 1.31  # blocked by the wall (radius 0.1)

    env.seed(0)
    env.set_init_state(INIT)
    env.reset()
    for _ in range(100):
        _, _, _, info = env.step(np.array([0.0, 1.0]))
    assert info["state"][1] > 2.5  # the open corridor lets it travel far


def test_velocity_is_clipped():
    env = make_state_env()
    env.seed(0)
    env.set_init_state(np.array([1.0, 1.0, 100.0, 0.0]))
    env.reset()
    _, _, _, info = env.step(np.array([0.0, 0.0]))
    assert abs(info["state"][2]) <= 5.0


def test_sparse_reward_at_target():
    env = PointMazeEnv(reward_type="sparse", reset_target=False, with_target=True)
    env.seed(0)
    env.set_init_state(np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0]))  # target on the agent
    env.reset()
    _, reward, _, _ = env.step(np.array([0.0, 0.0]))
    assert reward == 1.0


def test_dynamics_knobs_scale_model():
    base = PointMazeAgentEnv()
    shifted = PointMazeAgentEnv(damping_scale=3.0, density_scale=2.0)
    assert np.allclose(shifted.env.model.dof_damping, 3.0 * base.env.model.dof_damping)
    body_id = base.env.model.body("particle").id
    assert shifted.env.model.body_mass[body_id] == pytest.approx(
        2.0 * base.env.model.body_mass[body_id]
    )


def test_raw_maze_spec_swaps_maze():
    env = PointMazeAgentEnv(maze=MEDIUM_MAZE)
    assert env.env.str_maze_spec == MEDIUM_MAZE
    assert env.env.maze_arr.shape == (8, 8)


def test_maze_presets():
    assert MAZE_SPECS["u_maze"] == U_MAZE
    env = PointMazeAgentEnv(maze="medium")
    assert env.env.str_maze_spec == MEDIUM_MAZE


def test_umaze_measures_geodesic_and_straight_line():
    env = PointMazeAgentEnv(maze="u_maze")
    a = np.array([0.8, 0.8, 0.0, 0.0])  # bottom of the left arm
    # Same cell or line of sight: both distances are the straight line.
    near = env.measure(a, np.array([1.1, 0.6, 0, 0]))
    assert near["goal_distance"] == pytest.approx(np.hypot(0.3, 0.2))
    assert near["straight_distance"] == pytest.approx(np.hypot(0.3, 0.2))
    assert env.measure(a, np.array([0.8, 2.8, 0, 0]))["goal_distance"] == pytest.approx(2.0)
    # The other arm tip: two units apart in space, but the path bends around the
    # two top corners of the wall block, (1.3, 2.3) and (2.3, 2.3).
    b = np.array([2.8, 0.8, 0.0, 0.0])
    expected = 2 * np.hypot(0.5, 1.5) + 1.0
    across = env.measure(a, b)
    assert across["goal_distance"] == pytest.approx(expected)
    assert across["straight_distance"] == pytest.approx(2.0)
    assert env.measure(b, a)["goal_distance"] == pytest.approx(expected)
    # A batch of states against one goal, and a goal reachable around one corner.
    batch = np.stack([a, b, np.array([1.8, 2.8, 0, 0])])
    out = env.measure(batch, b)
    assert out["goal_distance"].shape == out["straight_distance"].shape == (3,)
    assert out["goal_distance"][1] == 0.0 and out["goal_distance"][0] == pytest.approx(expected)
    assert out["goal_distance"][2] == pytest.approx(np.hypot(0.5, 0.5) + np.hypot(0.5, 1.5))
    with pytest.raises(ValueError, match="inside a wall"):
        env.measure(np.array([1.8, 0.8, 0, 0]), b)
    env.close()


def test_medium_geodesic_does_not_pass_a_diagonal_wall_pinch():
    # Walls at cells (5, 5) and (6, 4) touch only at their corner (5.3, 4.3), which
    # the two free cells (5, 4) and (6, 5) share. The straight line runs through
    # that zero-width point; the particle has to go around wall (5, 5) through
    # its corners (4.3, 4.3), (4.3, 5.3) and (5.3, 5.3).
    env = PointMazeAgentEnv(maze="medium")
    a, b = np.array([4.8, 3.8, 0.0, 0.0]), np.array([5.8, 4.8, 0.0, 0.0])
    for start, goal in ((a, b), (b, a)):
        out = env.measure(start, goal)
        assert out["straight_distance"] == pytest.approx(np.sqrt(2))
        assert out["goal_distance"] == pytest.approx(2 + np.sqrt(2))
    env.close()


def test_measure_needs_a_goal():
    env = PointMazeAgentEnv(maze="u_maze")
    with pytest.raises(TypeError, match="got None"):
        env.measure(np.array([0.8, 0.8, 0.0, 0.0]), None)
    env.close()


def _clear_of_walls(env, xy):
    walls = env._wall_boxes
    dx = np.maximum(np.maximum(walls[:, 0] - xy[0], xy[0] - walls[:, 2]), 0.0)
    dy = np.maximum(np.maximum(walls[:, 1] - xy[1], xy[1] - walls[:, 3]), 0.0)
    return env._in_free_space(xy) and float(np.min(np.hypot(dx, dy))) >= TASK_WALL_MARGIN - 1e-9


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
def test_start_and_goal_samplers_cover_the_free_space(maze):
    env = PointMazeAgentEnv(maze=maze)
    init = env.sample_random_start_state(seed=3)
    goal = env.sample_random_goal_state(3, init)
    for state in (init, goal):
        assert _clear_of_walls(env, state[:2])
        assert np.all(np.abs(state[2:]) <= 5.3)
    assert np.array_equal(init, env.sample_random_start_state(seed=3))
    assert np.linalg.norm(goal[:2] - init[:2]) >= SUCCESS_DIST
    # draws reach the whole cell width minus the wall margin, not one band of it
    xy = np.array([env.sample_random_start_state(seed=k)[:2] for k in range(300)])
    offsets = (xy + QPOS_CELL_OFFSET) - np.round(xy + QPOS_CELL_OFFSET)
    assert offsets.min() < -0.35 and offsets.max() > 0.35
    env.close()


def test_task_velocity_zero():
    env = PointMazeAgentEnv(maze="medium", task_velocity="zero")
    init = env.sample_random_start_state(seed=5)
    goal = env.sample_random_goal_state(5, init)
    assert np.all(init[2:] == 0) and np.all(goal[2:] == 0)
    with pytest.raises(ValueError, match="task_velocity"):
        PointMazeAgentEnv(maze="medium", task_velocity="slow")
    env.close()


class TestSuccessCriterion:
    """success iff ||goal[:2] - cur[:2]|| < 0.5 maze units (half a cell).

    Boundary tests pinning a science constant — see docs/envs/pointmaze.md.
    """

    GOAL = np.array([1.0, 1.0, 2.0, -3.0])

    @pytest.fixture(scope="class")
    def env(self):
        return PointMazeAgentEnv()  # evaluate needs no rendering

    def test_distance_threshold_is_half_a_cell(self, env):
        assert env.evaluate(self.GOAL + np.array([0.49, 0, 0, 0]), self.GOAL).success
        assert not env.evaluate(self.GOAL + np.array([0.51, 0, 0, 0]), self.GOAL).success

    def test_velocities_excluded_from_success_but_in_state_dist(self, env):
        cur = self.GOAL + np.array([0.0, 0.0, 5.0, 5.0])  # same position, very different velocity
        result = env.evaluate(cur, self.GOAL)
        assert result.success
        assert result.metrics["state_dist"] == pytest.approx(np.sqrt(50))


# ------------------------------------------------------------- rendering (GL)


@needs_gl
def test_wrapper_prepare_and_step_render():
    env = PointMazeAgentEnv(render_size=32)
    assert isinstance(env, AgentEnv)
    obs, _state = env.reset(seed=1, state=INIT)
    assert obs["visual"].shape == (32, 32, 3) and obs["visual"].dtype == np.uint8
    assert obs["visual"].std() > 1  # not a blank frame
    assert obs["proprio"].shape == (4,)

    obses, states = env.step(np.zeros((3, 2)))
    assert obses["visual"].shape == (3, 32, 32, 3)
    assert states.shape == (3, 4)
    env.close()


@needs_gl
def test_render_camera_matches_dataset_convention():
    """The datasets were rendered through mujoco_py's offscreen free camera:
    lookat = median geom position, distance = stat.extent, bottom-up image.
    The camera must also be independent of where the particle starts."""
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    for init in (INIT, np.array([2.8, 0.9, 0.0, 0.0])):
        env = PointMazeEnv(render_size=64)
        env.prepare_for_render()
        env.set_init_state(init)
        env.reset()
        cam, renderer = env._camera, env._renderer
        assert cam is not None and renderer is not None
        assert np.allclose(cam.lookat[:2], [3.0, 3.0])  # static-geom median, both inits
        assert cam.distance == pytest.approx(env.model.stat.extent)
        assert (cam.azimuth, cam.elevation) == (90, -90)
        renderer.update_scene(env.data, camera=cam)
        raw = renderer.render()
        frames.append((env._render_frame(), raw))
        env.close()
    for flipped, raw in frames:
        assert np.array_equal(flipped, raw[::-1])  # mujoco_py bottom-up convention


@needs_gl
def test_make_env_and_sync_vectorization():
    venv = SyncVectorAgentEnv([lambda: make_env("point_maze", render_size=32) for _ in range(2)])
    try:
        inits = venv.sample_random_start_state([1, 2])
        goals = venv.sample_random_goal_state([1, 2], inits)
        assert inits.shape == (2, 4)
        venv.reset([1, 2], inits)
        obses, states = venv.step(np.zeros((2, 3, 2)))
        assert obses["visual"].shape == (2, 3, 32, 32, 3)
        result = venv.evaluate(states[:, -1], goals)
        assert result["success"].shape == (2,)
    finally:
        venv.close()

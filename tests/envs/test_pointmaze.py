import numpy as np
import pytest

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


def test_start_and_goal_samplers_umaze():
    env = PointMazeAgentEnv(maze="u_maze")
    init = env.sample_random_start_state(seed=3)
    goal = env.sample_random_goal_state(3, init)
    for state in (init, goal):
        x, y = state[0], state[1]
        assert ((0.5 <= x <= 1.1 or 2.5 <= x <= 3.1) and (0.5 <= y <= 3.1)) or (
            (1.1 < x < 2.5) and (2.5 <= y <= 3.1)
        )
        assert np.all(np.abs(state[2:]) <= 5.3)
    assert np.array_equal(init, env.sample_random_start_state(seed=3))
    assert not np.array_equal(init, goal)


def test_start_and_goal_samplers_medium_use_cells():
    env = PointMazeAgentEnv(maze="medium")
    init = env.sample_random_start_state(seed=3)
    goal = env.sample_random_goal_state(3, init)
    # positions are cell centers +- 0.25
    for state in (init, goal):
        cell = np.round(state[:2])
        assert np.all(np.abs(state[:2] - cell) <= 0.25 + 1e-9)
        assert tuple(cell) in {tuple(map(float, c)) for c in env.env.empty_and_goal_locations}
    assert tuple(np.round(goal[:2])) != tuple(np.round(init[:2]))  # the goal is another cell


class TestSuccessCriterion:
    """success iff ||goal[:2] - cur[:2]|| < 0.5 maze units (half a cell).

    Boundary tests pinning a science constant — see docs/envs/pointmaze.md.
    """

    GOAL = np.array([1.0, 1.0, 2.0, -3.0])

    def score(self, env, cur):
        env.bind_goal(self.GOAL)
        return env.evaluate(cur)

    @pytest.fixture(scope="class")
    def env(self):
        return PointMazeAgentEnv()  # evaluate needs no rendering

    def test_distance_threshold_is_half_a_cell(self, env):
        assert self.score(env, self.GOAL + np.array([0.49, 0, 0, 0])).success
        assert not self.score(env, self.GOAL + np.array([0.51, 0, 0, 0])).success

    def test_velocities_excluded_from_success_but_in_state_dist(self, env):
        cur = self.GOAL + np.array([0.0, 0.0, 5.0, 5.0])  # same position, very different velocity
        result = self.score(env, cur)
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
        venv.bind_goal(goals)
        result = venv.evaluate(states[:, -1])
        assert result["success"].shape == (2,)
    finally:
        venv.close()

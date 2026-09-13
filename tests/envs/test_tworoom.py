import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from jepa_agent.envs import AgentEnv  # noqa: E402
from jepa_agent.envs.registration import make_env  # noqa: E402
from jepa_agent.envs.tworoom import TwoRoomAgentEnv  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402

pytestmark = pytest.mark.env

RENDER = 64
# defaults: vertical wall at x=32 (width 6 -> band 29..35), door at y=30 (+-4)
WALL_X, DOOR_Y = 32, 30


@pytest.fixture
def env():
    return TwoRoomAgentEnv(render_size=RENDER)


def test_satisfies_protocol(env):
    assert isinstance(env, AgentEnv)


def test_reset_shapes_and_determinism(env):
    obs, state = env.reset(seed=3, state=np.array([15.0, 15.0]))
    assert obs["visual"].shape == (RENDER, RENDER, 3)
    assert obs["visual"].dtype == np.float32
    assert obs["visual"].min() >= 0 and obs["visual"].max() <= 255
    assert obs["proprio"].shape == (2,)
    assert np.allclose(state, [15.0, 15.0])

    obs2, state2 = env.reset(seed=3, state=np.array([15.0, 15.0]))
    assert np.array_equal(obs["visual"], obs2["visual"])
    assert np.array_equal(state, state2)


def test_free_space_step_doubles_action(env):
    env.reset(seed=0, state=np.array([15.0, 15.0]))
    actions = np.array([[1.0, 0.5], [-0.5, 1.0]])
    obses, states = env.step(actions)
    assert obses["visual"].shape == (2, RENDER, RENDER, 3)
    assert states.shape == (2, 2)
    # transitions move the dot by 2 * action in free space
    assert np.allclose(states[0], [17.0, 16.0], atol=1e-5)
    assert np.allclose(states[1], [16.0, 18.0], atol=1e-5)


def test_wall_blocks_crossing(env):
    # far from the door (y=50), pushing hard toward the right room
    env.reset(seed=0, state=np.array([20.0, 50.0]))
    _, states = env.step(np.array([[10.0, 0.0]]))
    assert states[0][0] < WALL_X - 2  # stopped at the left wall face


def test_door_lets_dot_through(env):
    # aligned with the door (y=30)
    env.reset(seed=0, state=np.array([25.0, float(DOOR_Y)]))
    _, states = env.step(np.array([[6.0, 0.0]]))
    assert states[0][0] > WALL_X  # crossed to the right room


def test_step_returns_one_frame_per_action(env):
    _, state_0 = env.reset(seed=1, state=np.array([15.0, 15.0]))
    obses, states = env.step(np.zeros((4, 2)))
    assert obses["visual"].shape == (4, RENDER, RENDER, 3)
    assert states.shape == (4, 2)
    assert np.allclose(state_0, states[-1])  # zero actions -> no motion


class TestSuccessCriterion:
    """success iff ||goal[:2] - cur[:2]|| < 4.5 px on the 65px grid.

    Boundary tests pinning a science constant — see docs/envs/tworoom.md.
    """

    GOAL = np.array([40.0, 30.0])

    def test_distance_threshold_is_4_5px(self, env):
        assert env.evaluate(self.GOAL + np.array([4.49, 0.0]), self.GOAL).success
        assert not env.evaluate(self.GOAL + np.array([4.51, 0.0]), self.GOAL).success

    def test_state_dist_metric_is_full_distance(self, env):
        result = env.evaluate(self.GOAL + np.array([3.0, 4.0]), self.GOAL)
        assert result.metrics["state_dist"] == pytest.approx(5.0)
        assert not result.success  # 5.0 > 4.5


def test_goal_is_in_the_other_room(env):
    init = env.sample_random_start_state(seed=5)
    goal = env.sample_random_goal_state(5, init)
    xs = sorted([init[0], goal[0]])
    assert xs[0] < WALL_X - 3 and xs[1] > WALL_X + 3  # opposite rooms
    assert np.array_equal(init, env.sample_random_start_state(seed=5))
    # a start the sampler did not draw: the goal still lands across the wall from it
    for start_x, other_side in ((10.0, "right"), (55.0, "left")):
        goal = env.sample_random_goal_state(5, np.array([start_x, 30.0]))
        assert (goal[0] > WALL_X) == (other_side == "right")


def test_random_tasks_follow_the_episode_layout(env):
    """Regression: random-state tasks once sampled against the constructor's wall
    while the episode's params moved it, so a task could start and end in the
    same room of the layout later passed to reset."""
    legacy = (
        env.sample_random_start_state(5),
        env.sample_random_goal_state(5, env.sample_random_start_state(5)),
    )
    start = env.sample_random_start_state(5, wall_location=torch.tensor(50), door_location=12)
    goal = env.sample_random_goal_state(5, start, wall_location=50, door_location=12)
    xs = sorted([start[0], goal[0]])
    assert xs[0] < 50 - 3 and xs[1] > 50 + 3  # opposite rooms of the EPISODE's wall
    assert env.env.wall_x.item() == WALL_X  # sampling moved nothing
    # no knobs: the constructor layout and the legacy pair, unchanged
    assert np.array_equal(env.sample_random_start_state(5), legacy[0])
    assert np.array_equal(env.sample_random_goal_state(5, legacy[0]), legacy[1])


def test_reset_params_move_the_layout(env):
    start = np.array([15.0, 15.0])
    obs_before, _ = env.reset(seed=0, state=start)
    obs_after, _ = env.reset(seed=0, state=start, wall_location=torch.tensor(45), door_location=12)
    assert env.env.wall_x.item() == 45 and env.env.hole_y.item() == 12
    assert not np.array_equal(obs_before["visual"], obs_after["visual"])
    env.reset(seed=0, state=start)  # no params: back to the constructor layout
    assert env.env.wall_x.item() == WALL_X and env.env.hole_y.item() == DOOR_Y
    env.reset(
        seed=0, state=start, door_location=20
    )  # one knob alone; the other is the constructor's
    assert env.env.wall_x.item() == WALL_X and env.env.hole_y.item() == 20


def test_layout_kwargs_at_construction():
    env = TwoRoomAgentEnv(wall_location=40, door_location=20, render_size=RENDER)
    assert env.env.wall_x.item() == 40 and env.env.hole_y.item() == 20


def test_unknown_knob_raises():
    with pytest.raises(TypeError, match="color"):
        TwoRoomAgentEnv(color="Red")  # type: ignore[call-arg]  # not a two-room knob


def test_make_env_and_sync_vectorization():
    venv = SyncVectorAgentEnv([lambda: make_env("tworoom", render_size=RENDER) for _ in range(2)])
    try:
        inits = venv.sample_random_start_state([1, 2])
        goals = venv.sample_random_goal_state([1, 2], inits)
        assert inits.shape == (2, 2)
        venv.reset([1, 2], inits)
        obses, states = venv.step(np.zeros((2, 3, 2)))
        assert obses["visual"].shape == (2, 3, RENDER, RENDER, 3)
        result = venv.evaluate(states[:, -1], goals)
        assert result["success"].shape == (2,)
        sub = venv.sub_env(0)
        assert isinstance(sub, AgentEnv)
    finally:
        venv.close()

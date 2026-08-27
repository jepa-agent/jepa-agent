import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from jepa_agent.envs import AgentEnv, LayoutShift, ShiftSpec, VisualShift  # noqa: E402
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


def test_prepare_shapes_and_determinism(env):
    obs, state = env.prepare(seed=3, init_state=np.array([15.0, 15.0]))
    assert obs["visual"].shape == (RENDER, RENDER, 3)
    assert obs["visual"].dtype == np.float32
    assert obs["visual"].min() >= 0 and obs["visual"].max() <= 255
    assert obs["proprio"].shape == (2,)
    assert np.allclose(state, [15.0, 15.0])

    obs2, state2 = env.prepare(seed=3, init_state=np.array([15.0, 15.0]))
    assert np.array_equal(obs["visual"], obs2["visual"])
    assert np.array_equal(state, state2)


def test_free_space_step_doubles_action(env):
    env.prepare(seed=0, init_state=np.array([15.0, 15.0]))
    actions = np.array([[1.0, 0.5], [-0.5, 1.0]])
    obses, _rewards, _dones, infos = env.step_multiple(actions)
    assert obses["visual"].shape == (2, RENDER, RENDER, 3)
    assert infos["state"].shape == (2, 2)
    # transitions move the dot by 2 * action in free space
    assert np.allclose(infos["state"][0], [17.0, 16.0], atol=1e-5)
    assert np.allclose(infos["state"][1], [16.0, 18.0], atol=1e-5)


def test_wall_blocks_crossing(env):
    # far from the door (y=50), pushing hard toward the right room
    env.prepare(seed=0, init_state=np.array([20.0, 50.0]))
    _, _, _, infos = env.step_multiple(np.array([[10.0, 0.0]]))
    assert infos["state"][0][0] < WALL_X - 2  # stopped at the left wall face


def test_door_lets_dot_through(env):
    # aligned with the door (y=30)
    env.prepare(seed=0, init_state=np.array([25.0, float(DOOR_Y)]))
    _, _, _, infos = env.step_multiple(np.array([[6.0, 0.0]]))
    assert infos["state"][0][0] > WALL_X  # crossed to the right room


def test_rollout_prepends_initial_frame(env):
    obses, states = env.rollout(seed=1, init_state=np.array([15.0, 15.0]), actions=np.zeros((4, 2)))
    assert obses["visual"].shape == (5, RENDER, RENDER, 3)
    assert states.shape == (5, 2)
    assert np.allclose(states[0], states[-1])  # zero actions -> no motion


class TestSuccessCriterion:
    """success iff ||goal[:2] - cur[:2]|| < 4.5 px on the 65px grid.

    Boundary tests pinning a science constant — see docs/envs/tworoom.md.
    """

    GOAL = np.array([40.0, 30.0])

    def test_distance_threshold_is_4_5px(self, env):
        assert env.eval_state(self.GOAL, self.GOAL + np.array([4.49, 0.0])).success
        assert not env.eval_state(self.GOAL, self.GOAL + np.array([4.51, 0.0])).success

    def test_state_dist_metric_is_full_distance(self, env):
        result = env.eval_state(self.GOAL, self.GOAL + np.array([3.0, 4.0]))
        assert result.metrics["state_dist"] == pytest.approx(5.0)
        assert not result.success  # 5.0 > 4.5


def test_sample_random_states_cross_the_wall(env):
    init, goal = env.sample_random_init_goal_states(seed=5)
    xs = sorted([init[0], goal[0]])
    assert xs[0] < WALL_X - 3 and xs[1] > WALL_X + 3  # opposite rooms
    init2, _ = env.sample_random_init_goal_states(seed=5)
    assert np.array_equal(init, init2)


def test_update_env_moves_layout(env):
    obs_before, _ = env.prepare(seed=0, init_state=np.array([15.0, 15.0]))
    env.update_env({"fix_wall_location": torch.tensor(45), "fix_door_location": 12})
    assert env.env.wall_x.item() == 45 and env.env.hole_y.item() == 12
    obs_after, _ = env.prepare(seed=0, init_state=np.array([15.0, 15.0]))
    assert not np.array_equal(obs_before["visual"], obs_after["visual"])
    env.update_env({})  # empty per-sample info is a no-op
    assert env.env.wall_x.item() == 45


def test_layout_shift_at_construction():
    env = TwoRoomAgentEnv(
        shift=ShiftSpec(layout=LayoutShift(wall_location=40, door_location=20)),
        render_size=RENDER,
    )
    assert env.env.wall_x.item() == 40 and env.env.hole_y.item() == 20


def test_unsupported_shift_axis_raises():
    with pytest.raises(ValueError, match="does not support shift axes"):
        TwoRoomAgentEnv(shift=ShiftSpec(visual=VisualShift(color="Red")))


def test_make_env_and_sync_vectorization():
    venv = SyncVectorAgentEnv([lambda: make_env("tworoom", render_size=RENDER) for _ in range(2)])
    try:
        inits, goals = venv.sample_random_init_goal_states([1, 2])
        assert inits.shape == (2, 2)
        obses, states = venv.rollout([1, 2], inits, np.zeros((2, 3, 2)))
        assert obses["visual"].shape == (2, 4, RENDER, RENDER, 3)
        result = venv.eval_state(goals, states[:, -1])
        assert result["success"].shape == (2,)
        sub = venv.sub_env(0)
        assert isinstance(sub, AgentEnv)
    finally:
        venv.close()

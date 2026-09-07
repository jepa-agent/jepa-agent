import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("metaworld")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.metaworld import MetaworldAgentEnv
from jepa_agent.envs.metaworld.env import MetaworldEnv
from jepa_agent.envs.registration import make_env
from jepa_agent.envs.vector import SyncVectorAgentEnv

pytestmark = pytest.mark.env

TASK = "drawer-open-v3"


def gl_available() -> bool:
    env = None
    try:
        env = MetaworldEnv(task_name=TASK, render_size=16)
        env.reset()
        env.render()
        return True
    except Exception:
        return False
    finally:
        if env is not None:
            env.close()  # release the GL context even if reset()/render() raised


needs_gl = pytest.mark.skipif(
    not gl_available(), reason="no GL backend (set MUJOCO_GL=osmesa/egl with GL libs present)"
)

# ---------------------------------------------------------------- no GL


def test_registry_factory_builds_the_wrapper():
    env = make_env("metaworld", task_name=TASK, render_size=16)
    assert isinstance(env, MetaworldAgentEnv)
    assert isinstance(env, AgentEnv)
    env.close()


def test_state_is_qpos_qvel_and_proprio_is_hand4():
    env = MetaworldEnv(task_name=TASK, render_size=16)
    assert env.state_dim == env._nq + env._nv
    assert env.action_dim == 4
    assert env.proprio_dim == 4  # hand4 default: hand xyz + gripper
    full = MetaworldEnv(task_name=TASK, render_size=16, proprio_mode="full39")
    assert full.proprio_dim == int(full.env.observation_space.shape[0])
    env.close()
    full.close()


def test_task_split_test_is_usable():
    # Regression: MT1 has an empty native test split, so task_split="test" must still
    # build a non-empty (held-out) task pool rather than crash on randint(0).
    test_env = MetaworldEnv(task_name=TASK, render_size=16, task_split="test")
    train_env = MetaworldEnv(task_name=TASK, render_size=16, task_split="train")
    assert len(test_env._tasks) > 0 and len(train_env._tasks) > 0
    test_env.close()
    train_env.close()


def test_invalid_task_split_fails_fast():
    # A typo must raise, not silently fall through to the held-out split.
    with pytest.raises(ValueError, match="task_split"):
        MetaworldEnv(task_name=TASK, render_size=16, task_split="trian")


class TestSuccessCriterion:
    """success iff ||goal - cur|| < 0.03 over the raw full state (qpos||qvel).

    Boundary tests pinning a science constant — see docs/envs/metaworld.md.
    A change here must move the doc and SUCCESS_EPS together.
    """

    @pytest.fixture(scope="class")
    def env(self):
        e = MetaworldAgentEnv(task_name=TASK, render_size=16)  # eval_state needs no rendering
        yield e
        e.close()

    def test_threshold_is_three_hundredths(self, env):
        goal = np.zeros(env.env.state_dim)
        near = goal.copy()
        near[0] = 0.029
        far = goal.copy()
        far[0] = 0.031
        assert env.eval_state(goal, near).success
        assert not env.eval_state(goal, far).success

    def test_state_dist_is_full_state_l2(self, env):
        goal = np.zeros(env.env.state_dim)
        cur = goal.copy()
        cur[:2] = [0.3, 0.4]
        result = env.eval_state(goal, cur)
        assert not result.success
        assert result.metrics["state_dist"] == pytest.approx(0.5)


# ------------------------------------------------------------- rendering (GL)


@needs_gl
def test_wrapper_prepare_and_rollout_render():
    env = MetaworldAgentEnv(task_name=TASK, render_size=32)
    init, _goal = env.sample_random_init_goal_states(seed=1)
    obs, state = env.prepare(seed=1, init_state=init)
    assert obs["visual"].shape == (32, 32, 3) and obs["visual"].dtype == np.uint8
    assert obs["visual"].std() > 1  # not a blank frame
    assert obs["proprio"].shape == (4,)
    assert state.shape == (env.env.state_dim,)

    obses, states = env.rollout(seed=1, init_state=init, actions=np.zeros((3, 4)))
    assert obses["visual"].shape == (4, 32, 32, 3)
    assert states.shape == (4, env.env.state_dim)
    env.close()


@needs_gl
def test_make_env_and_sync_vectorization():
    venv = SyncVectorAgentEnv(
        [lambda: make_env("metaworld", task_name=TASK, render_size=32) for _ in range(2)]
    )
    try:
        inits, goals = venv.sample_random_init_goal_states([1, 2])
        obses, states = venv.rollout([1, 2], inits, np.zeros((2, 3, 4)))
        assert obses["visual"].shape == (2, 4, 32, 32, 3)
        result = venv.eval_state(goals, states[:, -1])
        assert result["success"].shape == (2,)
    finally:
        venv.close()

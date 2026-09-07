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


def test_state_layout_and_proprio_is_hand4():
    env = MetaworldEnv(task_name=TASK, render_size=16)
    # state = [MW obs (obs_dim, incl. goal) | qpos | qvel | native success flag]
    assert env.state_dim == env._obs_dim + env._nq + env._nv + 1
    assert env.action_dim == 4
    assert env.proprio_dim == 4  # hand4 default: hand xyz + gripper
    full = MetaworldEnv(task_name=TASK, render_size=16, proprio_mode="full39")
    assert full.proprio_dim == full._obs_dim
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
    """Success is Meta-World's own per-task criterion (an environment-space test, e.g.
    "the drawer is at the open position"), carried as the last state dim — NOT a raw-state
    L2 match. eval_state reads that flag; `obj_to_goal` is a continuous "how far from the
    goal" diagnostic. Pins the criterion — see docs/envs/metaworld.md.
    """

    @pytest.fixture(scope="class")
    def env(self):
        e = MetaworldAgentEnv(task_name=TASK, render_size=16)  # eval_state needs no rendering
        yield e
        e.close()

    def test_success_reads_native_flag(self, env):
        n = env.env.state_dim
        succeeded = np.zeros(n)
        succeeded[-1] = 1.0  # sim's info["success"] carried in the last state dim
        not_yet = np.zeros(n)
        assert env.eval_state(np.zeros(n), succeeded).success
        assert not env.eval_state(np.zeros(n), not_yet).success

    def test_obj_to_goal_distance_metric(self, env):
        n = env.env.state_dim
        cur = np.zeros(n)
        cur[4:7] = [0.3, 0.4, 0.0]  # object xyz  = obs[4:7]
        cur[36:39] = [0.0, 0.0, 0.0]  # goal xyz    = obs[36:39]
        result = env.eval_state(np.zeros(n), cur)
        assert result.metrics["obj_to_goal"] == pytest.approx(0.5)
        assert not result.success  # last dim is 0 -> not a success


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
def test_prepare_restores_the_task_goal():
    # Regression for the restore bug: set_env_state drops _target_pos, so without the
    # goal-rewrite prepare() would land on a re-randomized goal. The restored state's
    # goal slice (obs[36:39]) must match the goal stored in init_state.
    env = MetaworldAgentEnv(task_name=TASK, render_size=16)
    init, _goal = env.sample_random_init_goal_states(seed=3)
    _obs, state = env.prepare(seed=3, init_state=init)
    assert np.allclose(state[36:39], init[36:39], atol=1e-5)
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

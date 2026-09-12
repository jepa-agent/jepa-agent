import numpy as np
import pytest

pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.pusht import PushTAgentEnv
from jepa_agent.envs.vector import SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.envs.vector_async import AsyncVectorAgentEnv
from jepa_agent.modalities import Modality

pytestmark = pytest.mark.env

N, RENDER = 3, 32
SEEDS = [11, 22, 33]


def env_fns():
    return [lambda: PushTAgentEnv(render_size=RENDER) for _ in range(N)]


@pytest.fixture(scope="module")
def sync_env():
    env = SyncVectorAgentEnv(env_fns())
    yield env
    env.close()


@pytest.fixture(scope="module")
def async_env():
    env = AsyncVectorAgentEnv(env_fns())
    yield env
    env.close()


def test_sync_is_a_vector_env(sync_env):
    assert isinstance(sync_env, VectorAgentEnv)
    assert sync_env.num_envs == N


def test_sync_batched_shapes(sync_env):
    inits = sync_env.sample_random_start_state(SEEDS)
    goals = sync_env.sample_random_goal_state(SEEDS, inits)
    assert inits.shape == (N, 7) and goals.shape == (N, 7)
    obses, states = sync_env.reset(SEEDS, inits)
    assert obses[Modality.VISUAL].shape == (N, RENDER, RENDER, 3)
    assert states.shape == (N, 7)

    actions = np.zeros((N, 4, 2))
    obses, stepped = sync_env.step(actions)
    assert obses[Modality.VISUAL].shape == (N, 4, RENDER, RENDER, 3)
    assert stepped.shape == (N, 4, 7)

    result = sync_env.evaluate(states, goals)  # (N, S) -> (N,)
    assert result["success"].shape == (N,)
    assert result["state_dist"].shape == (N,)
    per_step = sync_env.evaluate(stepped, goals)  # (N, T, S) -> (N, T): one verdict per env step
    assert per_step["success"].shape == (N, 4) and per_step["success"].dtype == bool
    assert per_step["state_dist"].shape == (N, 4)


def test_evaluate_at_the_goal_is_a_success(sync_env):
    inits = sync_env.sample_random_start_state(SEEDS)
    goals = sync_env.sample_random_goal_state(SEEDS, inits)
    assert sync_env.evaluate(goals, goals)["success"].all()
    assert not sync_env.evaluate(inits, goals)["success"].all()


def test_sub_env_is_agent_env(sync_env):
    sub = sync_env.sub_env(1)
    assert isinstance(sub, AgentEnv)
    sub.reset(seed=4, state=sub.sample_random_start_state(seed=4))
    obses, _states = sub.step(np.zeros((3, 2)))
    assert obses[Modality.VISUAL].shape == (3, RENDER, RENDER, 3)


def test_async_sub_env_unsupported(async_env):
    with pytest.raises(NotImplementedError, match="SyncVectorAgentEnv"):
        async_env.sub_env(0)


def test_async_equals_sync(sync_env, async_env):
    """The index-slicing shim must give every worker its own seed/state/actions."""
    inits, inits_a = (
        sync_env.sample_random_start_state(SEEDS),
        async_env.sample_random_start_state(SEEDS),
    )
    goals = sync_env.sample_random_goal_state(SEEDS, inits)
    goals_a = async_env.sample_random_goal_state(SEEDS, inits_a)
    assert np.array_equal(inits, inits_a)
    assert np.array_equal(goals, goals_a)

    rng = np.random.RandomState(0)
    actions = rng.uniform(-0.5, 0.5, size=(N, 5, 2))
    params = [{"shape": "L"}, {"shape": "T"}, {"shape": "Z"}]  # per-row, so the shim must slice
    sync_env.reset(SEEDS, inits, params)
    async_env.reset(SEEDS, inits, params)
    obs_s, states_s = sync_env.step(actions)
    obs_a, states_a = async_env.step(actions)
    assert np.array_equal(states_s, states_a)
    assert np.array_equal(obs_s[Modality.VISUAL], obs_a[Modality.VISUAL])

    eval_s = sync_env.evaluate(states_s[:, -1], goals=goals)
    eval_a = async_env.evaluate(states_a[:, -1], goals=goals)
    assert np.array_equal(eval_s["success"], eval_a["success"])
    assert np.allclose(eval_s["state_dist"], eval_a["state_dist"])


def test_envs_actually_differ_across_indices(sync_env):
    """Guard against broadcast bugs: different seeds must give different states."""
    inits = sync_env.sample_random_start_state(SEEDS)
    assert not np.array_equal(inits[0], inits[1])


def test_reset_applies_per_index_params(sync_env):
    inits = sync_env.sample_random_start_state(SEEDS)
    sync_env.reset(SEEDS, inits, [{"shape": "L"}, {"shape": "Z"}, {"shape": "T"}])
    assert [e.sim.shape for e in sync_env.envs] == ["L", "Z", "T"]


def test_sync_and_async_sampling_forward_per_episode_params(sync_env, async_env):
    params = [{"shape": "L", "goal_color": None}, {"shape": "T"}, {"shape": "Z"}]
    starts = sync_env.sample_random_start_state(SEEDS, params)
    async_starts = async_env.sample_random_start_state(SEEDS, params)
    np.testing.assert_array_equal(starts, async_starts)
    np.testing.assert_array_equal(
        sync_env.sample_random_goal_state(SEEDS, starts, params),
        async_env.sample_random_goal_state(SEEDS, async_starts, params),
    )

import numpy as np
import pytest

pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

from jepa_agent.envs import AgentEnv
from jepa_agent.envs.pusht import PushTAgentEnv
from jepa_agent.envs.vector import (
    AsyncVectorAgentEnv,
    SyncVectorAgentEnv,
    VectorAgentEnv,
)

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


def test_sync_satisfies_protocol(sync_env):
    assert isinstance(sync_env, VectorAgentEnv)
    assert sync_env.num_envs == N


def test_sync_batched_shapes(sync_env):
    inits, goals = sync_env.sample_random_init_goal_states(SEEDS)
    assert inits.shape == (N, 7)
    obses, states = sync_env.prepare(SEEDS, inits)
    assert obses["visual"].shape == (N, RENDER, RENDER, 3)
    assert states.shape == (N, 7)

    actions = np.zeros((N, 4, 2))
    obses, stepped = sync_env.step_multiple(actions)
    assert obses["visual"].shape == (N, 4, RENDER, RENDER, 3)
    assert stepped.shape == (N, 4, 7)

    result = sync_env.eval_state(goals, states)
    assert result["success"].shape == (N,)
    assert result["state_dist"].shape == (N,)


def test_sync_goal_conditioned_step(sync_env):
    inits, goals = sync_env.sample_random_init_goal_states(SEEDS)
    sync_env.prepare(SEEDS, inits, goals)

    feedback = sync_env.step(np.zeros((N, 4, 2)))
    # T+1 frames incl. the acted-on frame; per-env-step success verdicts
    assert feedback.obs["visual"].shape == (N, 5, RENDER, RENDER, 3)
    assert feedback.success.shape == (N, 4) and feedback.success.dtype == bool
    # incremental: a second call continues without re-preparing
    feedback = sync_env.step(np.zeros((N, 2, 2)))
    assert feedback.obs["visual"].shape == (N, 3, RENDER, RENDER, 3)


def test_sub_env_is_agent_env(sync_env):
    sub = sync_env.sub_env(1)
    assert isinstance(sub, AgentEnv)
    init, _ = sub.sample_random_init_goal_states(seed=4)
    sub.prepare(seed=4, init_state=init)
    obses, _states = sub.step_multiple(np.zeros((3, 2)))
    assert obses["visual"].shape == (3, RENDER, RENDER, 3)


def test_async_sub_env_unsupported(async_env):
    with pytest.raises(NotImplementedError, match="SyncVectorAgentEnv"):
        async_env.sub_env(0)


def test_async_equals_sync(sync_env, async_env):
    """The index-slicing shim must give every worker its own seed/state/actions."""
    inits, goals = sync_env.sample_random_init_goal_states(SEEDS)
    inits_a, goals_a = async_env.sample_random_init_goal_states(SEEDS)
    assert np.array_equal(inits, inits_a)
    assert np.array_equal(goals, goals_a)

    rng = np.random.RandomState(0)
    actions = rng.uniform(-0.5, 0.5, size=(N, 5, 2))
    sync_env.prepare(SEEDS, inits)
    async_env.prepare(SEEDS, inits)
    obs_s, states_s = sync_env.step_multiple(actions)
    obs_a, states_a = async_env.step_multiple(actions)
    assert np.array_equal(states_s, states_a)
    assert np.array_equal(obs_s["visual"], obs_a["visual"])

    eval_s = sync_env.eval_state(goals, states_s[:, -1])
    eval_a = async_env.eval_state(goals, states_a[:, -1])
    assert np.array_equal(eval_s["success"], eval_a["success"])
    assert np.allclose(eval_s["state_dist"], eval_a["state_dist"])


def test_envs_actually_differ_across_indices(sync_env):
    """Guard against broadcast bugs: different seeds must give different states."""
    inits, _ = sync_env.sample_random_init_goal_states(SEEDS)
    assert not np.array_equal(inits[0], inits[1])


def test_update_env_per_index(sync_env):
    sync_env.update_env([{"shape": "L"}, {"shape": "Z"}, {"shape": "T"}])
    assert [e.sim.shape for e in sync_env.envs] == ["L", "Z", "T"]

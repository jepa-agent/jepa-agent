"""The env contract on a scripted env: the four verbs, the two opt-ins, and
the obs helper."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from jepa_agent.envs import AgentEnv, EvalResult, stack_obs_dicts
from jepa_agent.modalities import Modality

STATE_DIM = 3
OBS_SHAPE = (4, 4, 3)


class ScriptedEnv(AgentEnv):
    """Deterministic dummy env: the state increments by the action each step;
    ``reset`` renders zeros, ``step`` renders ones."""

    def __init__(self) -> None:
        self._state = np.zeros(STATE_DIM)

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return np.random.RandomState(seed).rand(STATE_DIM)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        rs = np.random.RandomState(seed)
        rs.rand(STATE_DIM)  # the start's draw
        return rs.rand(STATE_DIM)

    def reset(self, seed: int, state: np.ndarray) -> tuple[dict[Modality, np.ndarray], np.ndarray]:
        self._state = np.asarray(state, dtype=np.float64).copy()
        return {Modality.VISUAL: np.zeros(OBS_SHAPE)}, self._state.copy()

    def step(self, actions: np.ndarray) -> tuple[dict[Modality, np.ndarray], np.ndarray]:
        states = []
        for action in actions:
            self._state = self._state + action
            states.append(self._state.copy())
        return {Modality.VISUAL: np.ones((len(actions), *OBS_SHAPE))}, np.stack(states)

    def evaluate(self, state: np.ndarray, goal: Any) -> EvalResult:
        if goal is None:
            raise TypeError("ScriptedEnv.evaluate() judges a goal state; got None")
        dist = float(np.linalg.norm(np.asarray(goal, dtype=np.float64) - state))
        return EvalResult(success=dist < 0.1, metrics={"state_dist": dist})


class NoTaskDistribution(ScriptedEnv):
    """An env that keeps the base class's opt-in defaults."""

    sample_random_start_state = AgentEnv.sample_random_start_state
    sample_random_goal_state = AgentEnv.sample_random_goal_state


class HalfAnEnv(AgentEnv):
    def reset(self, seed: int, state: np.ndarray) -> tuple[dict[Modality, np.ndarray], np.ndarray]:
        return {}, state


def test_scripted_env_is_an_agent_env() -> None:
    assert isinstance(ScriptedEnv(), AgentEnv)


def test_incomplete_env_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        HalfAnEnv()  # type: ignore[abstract]


def test_reset_rejects_unknown_params() -> None:
    with pytest.raises(TypeError, match="shape"):
        ScriptedEnv().reset(seed=0, state=np.zeros(STATE_DIM), shape="L")  # type: ignore[call-arg]


def test_random_task_distribution_opt_in() -> None:
    env = NoTaskDistribution()
    with pytest.raises(NotImplementedError, match="random start distribution"):
        env.sample_random_start_state(0)
    with pytest.raises(NotImplementedError, match="random task distribution"):
        env.sample_random_goal_state(0, np.zeros(STATE_DIM))


def test_samplers_are_seeded_and_distinct() -> None:
    env = ScriptedEnv()
    start = env.sample_random_start_state(3)
    np.testing.assert_array_equal(start, env.sample_random_start_state(3))
    goal = env.sample_random_goal_state(3, start)
    np.testing.assert_array_equal(goal, env.sample_random_goal_state(3, start))
    assert not np.array_equal(start, goal)


def test_close_is_a_no_op_by_default() -> None:
    ScriptedEnv().close()


def test_reset_then_step_returns_frames_and_states() -> None:
    env = ScriptedEnv()
    init_state = np.zeros(STATE_DIM)
    obs_0, state_0 = env.reset(seed=0, state=init_state)
    obses, states = env.step(np.ones((5, STATE_DIM)))
    assert obses[Modality.VISUAL].shape == (5, *OBS_SHAPE)
    assert states.shape == (5, STATE_DIM)
    np.testing.assert_array_equal(state_0, init_state)
    np.testing.assert_array_equal(states[-1], np.full(STATE_DIM, 5.0))
    # the initial frame comes from reset (zeros), stepped frames from step (ones)
    assert obs_0[Modality.VISUAL].sum() == 0
    assert obses[Modality.VISUAL].min() == 1


def test_step_is_incremental() -> None:
    env = ScriptedEnv()
    env.reset(seed=0, state=np.zeros(STATE_DIM))
    env.step(np.ones((1, STATE_DIM)))
    _, states = env.step(np.ones((1, STATE_DIM)))  # continues from 1, not from 0
    np.testing.assert_array_equal(states[-1], np.full(STATE_DIM, 2.0))


def test_evaluate_scores_a_state_under_a_task() -> None:
    env = ScriptedEnv()
    goal = np.zeros(STATE_DIM)
    result = env.evaluate(np.zeros(STATE_DIM), goal=goal)
    assert result.success
    assert result.metrics["state_dist"] == 0.0
    assert not env.evaluate(np.ones(STATE_DIM), goal).success


def test_evaluate_without_a_task_raises() -> None:
    with pytest.raises(TypeError, match="goal state"):
        ScriptedEnv().evaluate(np.zeros(STATE_DIM), None)


def test_evaluate_is_pure() -> None:
    env = ScriptedEnv()
    goal = np.full(STATE_DIM, 2.0)
    env.reset(seed=0, state=np.zeros(STATE_DIM))
    _, states = env.step(np.ones((2, STATE_DIM)))
    assert [env.evaluate(s, goal).success for s in states] == [False, True]
    env.reset(seed=1, state=np.ones(STATE_DIM))  # the sim moved; the verdicts did not
    assert [env.evaluate(s, goal).success for s in states] == [False, True]


def test_stack_obs_dicts() -> None:
    dcts: list[Mapping[Modality, np.ndarray]] = [
        {Modality.VISUAL: np.full(OBS_SHAPE, i), Modality.PROPRIO: np.full(2, i)} for i in range(3)
    ]
    stacked = stack_obs_dicts(dcts)
    assert stacked[Modality.VISUAL].shape == (3, *OBS_SHAPE)
    assert stacked[Modality.PROPRIO].shape == (3, 2)
    np.testing.assert_array_equal(stacked[Modality.PROPRIO][:, 0], np.arange(3))


def test_stack_obs_dicts_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        stack_obs_dicts([])

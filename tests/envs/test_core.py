from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from jepa_agent.envs import (
    AgentEnv,
    BaseEnvWrapper,
    DynamicsShift,
    EvalResult,
    Feedback,
    ShiftSpec,
    VisualShift,
    stack_obs_dicts,
)

STATE_DIM = 3
OBS_SHAPE = (4, 4, 3)


class ScriptedEnv(BaseEnvWrapper):
    """Deterministic dummy env: state increments by the action each step."""

    SUPPORTED_SHIFT_AXES = frozenset({"visual"})

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rs = np.random.RandomState(seed)
        return rs.rand(STATE_DIM), rs.rand(STATE_DIM)

    def _prepare(
        self, seed: int, init_state: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self._state = init_state.astype(np.float64)
        return {"visual": np.zeros(OBS_SHAPE)}, self._state.copy()

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
        states = []
        for action in actions:
            self._state = self._state + action
            states.append(self._state.copy())
        num_steps = len(actions)
        obses = {"visual": np.ones((num_steps, *OBS_SHAPE))}
        return (
            obses,
            np.zeros(num_steps),
            np.zeros(num_steps, dtype=bool),
            {"state": np.stack(states)},
        )

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=dist < 0.1, metrics={"state_dist": dist})


class NotAnEnv:
    def prepare(self, seed: int, init_state: np.ndarray) -> None:
        pass


def test_scripted_env_satisfies_protocol() -> None:
    assert isinstance(ScriptedEnv(), AgentEnv)


def test_incomplete_class_fails_protocol() -> None:
    assert not isinstance(NotAnEnv(), AgentEnv)


def test_shift_spec_axes() -> None:
    assert ShiftSpec().axes == ()
    spec = ShiftSpec(visual=VisualShift(color="red"), dynamics=DynamicsShift(density_scale=1.5))
    assert spec.axes == ("visual", "dynamics")


def test_unsupported_shift_axis_raises() -> None:
    with pytest.raises(ValueError, match="dynamics"):
        ScriptedEnv(shift=ShiftSpec(dynamics=DynamicsShift(damping_scale=2.0)))


def test_supported_shift_axis_accepted() -> None:
    env = ScriptedEnv(shift=ShiftSpec(visual=VisualShift(color="red")))
    assert env.shift.visual is not None
    assert env.shift.visual.color == "red"


def test_update_env_opt_in() -> None:
    with pytest.raises(NotImplementedError):
        ScriptedEnv().update_env({"color": "red"})


def test_rollout_prepends_initial_frame() -> None:
    env = ScriptedEnv()
    init_state = np.zeros(STATE_DIM)
    actions = np.ones((5, STATE_DIM))
    obses, states = env.rollout(seed=0, init_state=init_state, actions=actions)
    assert obses["visual"].shape == (6, *OBS_SHAPE)
    assert states.shape == (6, STATE_DIM)
    np.testing.assert_array_equal(states[0], init_state)
    np.testing.assert_array_equal(states[-1], np.full(STATE_DIM, 5.0))
    # first frame comes from prepare (zeros), later frames from step_multiple (ones)
    assert obses["visual"][0].sum() == 0
    assert obses["visual"][1:].min() == 1


def test_eval_result() -> None:
    env = ScriptedEnv()
    goal = np.zeros(STATE_DIM)
    result = env.eval_state(goal, np.zeros(STATE_DIM))
    assert result.success
    assert result.metrics["state_dist"] == 0.0
    assert not env.eval_state(goal, np.ones(STATE_DIM)).success


def test_step_is_incremental_and_goal_conditioned() -> None:
    env = ScriptedEnv()
    goal = np.full(STATE_DIM, 2.0)
    env.prepare(seed=0, init_state=np.zeros(STATE_DIM), goal=goal)

    fb = env.step(np.ones((1, STATE_DIM)))  # state 0 -> 1
    assert isinstance(fb, Feedback)
    # T+1 frames incl. the acted-on frame (prepare's zeros, then step's ones)
    assert fb.obs["visual"].shape == (2, *OBS_SHAPE)
    assert fb.obs["visual"][0].sum() == 0 and fb.obs["visual"][1].min() == 1
    assert not fb.success.any()

    fb = env.step(np.ones((1, STATE_DIM)))  # continues: state 1 -> 2 == goal
    assert fb.success.any()
    # incremental == re-simulating the full prefix from scratch
    replay = ScriptedEnv()
    replay.prepare(seed=0, init_state=np.zeros(STATE_DIM), goal=goal)
    replayed = replay.step(np.ones((2, STATE_DIM)))
    assert replayed.success.tolist() == [False, True]
    np.testing.assert_array_equal(replay._state, env._state)


def test_step_success_checks_every_state_in_the_block() -> None:
    # reach-then-leave inside one block still counts: the block passes through
    # the goal at its first state and ends far away.
    env = ScriptedEnv()
    goal = np.ones(STATE_DIM)
    env.prepare(seed=0, init_state=np.zeros(STATE_DIM), goal=goal)
    # states 1, 2, 3; the goal is hit at state 1 only — and the verdicts say where
    assert env.step(np.ones((3, STATE_DIM))).success.tolist() == [True, False, False]


def test_step_without_goal_runs_to_budget() -> None:
    env = ScriptedEnv()
    env.prepare(seed=0, init_state=np.zeros(STATE_DIM))  # goal-free episode
    success = env.step(np.ones((3, STATE_DIM))).success
    assert success.shape == (3,) and not success.any()


def test_step_before_prepare_raises() -> None:
    with pytest.raises(RuntimeError, match="before prepare"):
        ScriptedEnv().step(np.ones((1, STATE_DIM)))


def test_prepare_rejects_unscorable_goal_format() -> None:
    with pytest.raises(TypeError, match="cannot score goal format"):
        ScriptedEnv().prepare(seed=0, init_state=np.zeros(STATE_DIM), goal="reach the corner")


def test_stack_obs_dicts() -> None:
    dcts: list[Mapping[str, np.ndarray]] = [
        {"visual": np.full(OBS_SHAPE, i), "proprio": np.full(2, i)} for i in range(3)
    ]
    stacked = stack_obs_dicts(dcts)
    assert stacked["visual"].shape == (3, *OBS_SHAPE)
    assert stacked["proprio"].shape == (3, 2)
    np.testing.assert_array_equal(stacked["proprio"][:, 0], np.arange(3))


def test_stack_obs_dicts_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        stack_obs_dicts([])

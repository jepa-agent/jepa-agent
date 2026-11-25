"""The gym view of an AgentEnv on a scripted point env: task sources, the
five-tuple, the step budget, spaces, and the public ``jepa_agent.make``."""

import contextlib
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from gymnasium import spaces

import jepa_agent
from jepa_agent.envs import AgentEnv, EvalResult, Task
from jepa_agent.envs.gym_env import GymEnv, make
from jepa_agent.envs.registration import register_env

pytestmark = pytest.mark.env

STATE_DIM = 2
RENDER = 4


class PointEnv(AgentEnv):
    """A point on the plane: the state moves by the action; the frame encodes
    the position in its first pixel; proprio is the position."""

    action_dim = STATE_DIM

    def __init__(self) -> None:
        self._pos = np.zeros(STATE_DIM)
        self.resets = 0
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def _obs(self) -> dict[str, np.ndarray]:
        visual = np.zeros((RENDER, RENDER, 3), dtype=np.uint8)
        visual[0, 0, :STATE_DIM] = np.clip(self._pos * 10 + 128, 0, 255).astype(np.uint8)
        return {"visual": visual, "proprio": self._pos.astype(np.float32)}

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return np.random.RandomState(seed).uniform(-1, 1, STATE_DIM)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        rs = np.random.RandomState(seed)
        rs.uniform(-1, 1, STATE_DIM)  # the start's draw
        return start_state + rs.uniform(1, 2, STATE_DIM)

    def reset(self, seed: int, state: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self.resets += 1
        self._pos = np.asarray(state, dtype=np.float64).copy()
        return self._obs(), self._pos.copy()

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        frames, states = [], []
        for action in actions:
            self._pos = self._pos + action
            frames.append(self._obs())
            states.append(self._pos.copy())
        return {key: np.stack([f[key] for f in frames]) for key in frames[0]}, np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError("PointEnv judges a goal state; got None")
        dist = float(np.linalg.norm(np.asarray(task) - state))
        return EvalResult(success=dist < 1e-6, metrics={"goal_distance": dist})


class NoActionDimEnv(PointEnv):
    action_dim = None  # type: ignore[assignment]


class FloatFramePointEnv(PointEnv):
    """Float frames in [0, 255], as TwoRoom emits."""

    def _obs(self) -> dict[str, np.ndarray]:
        obs = super()._obs()
        return {**obs, "visual": obs["visual"].astype(np.float32) + 0.4}


class TwoViewPointEnv(PointEnv):
    """Two RGB views on the channel axis, as ManiSkill's views=[side, wrist] emits."""

    def _obs(self) -> dict[str, np.ndarray]:
        obs = super()._obs()
        return {**obs, "visual": np.concatenate([obs["visual"], 255 - obs["visual"]], axis=-1)}


class BoundedPointEnv(PointEnv):
    action_low = np.array([-1.0, -1.0])
    action_high = np.array([1.0, 1.0])


class NoGoalSampler(PointEnv):
    sample_random_goal_state = AgentEnv.sample_random_goal_state


class NoStartSampler(PointEnv):
    sample_random_start_state = AgentEnv.sample_random_start_state


class NumpyVerdictEnv(PointEnv):
    """Returns the verdict as ``np.bool_``, as numpy comparisons do."""

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        result = super().evaluate(state, task)
        return EvalResult(success=np.bool_(result.success), metrics=result.metrics)  # type: ignore[arg-type]


class ParamEnv(PointEnv):
    """Records the per-episode knobs of every reset (PushT's shape, TwoRoom's door)."""

    def __init__(self) -> None:
        super().__init__()
        self.params: list[dict[str, Any]] = []

    def reset(
        self, seed: int, state: np.ndarray, **params: Any
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self.params.append(params)
        return super().reset(seed, state)


with contextlib.suppress(ValueError):  # already registered by an earlier import
    register_env("test_gym_point", PointEnv)


def test_reset_returns_the_first_frame_and_the_goal_frame():
    env = GymEnv(PointEnv())
    obs, info = env.reset(seed=3)
    assert obs["visual"].shape == (RENDER, RENDER, 3) and obs["visual"].dtype == np.uint8
    assert obs["proprio"].shape == (STATE_DIM,)
    assert set(info) == {"goal"}
    assert info["goal"]["visual"].shape == (RENDER, RENDER, 3)
    assert not np.array_equal(info["goal"]["proprio"], obs["proprio"])
    # the goal frame was rendered at the goal, then the world restored to the start
    np.testing.assert_allclose(obs["proprio"], env.world.sample_random_start_state(3), rtol=1e-6)
    assert env.task is not None and env.task.state_g is not None


def test_reset_is_seeded():
    env = GymEnv(PointEnv())
    obs_a, info_a = env.reset(seed=7)
    obs_b, info_b = env.reset(seed=7)
    np.testing.assert_array_equal(obs_a["proprio"], obs_b["proprio"])
    np.testing.assert_array_equal(info_a["goal"]["proprio"], info_b["goal"]["proprio"])
    obs_c, _ = env.reset(seed=8)
    assert not np.array_equal(obs_a["proprio"], obs_c["proprio"])


def test_reset_without_a_seed_draws_from_the_env_rng():
    env = GymEnv(PointEnv())
    env.reset(seed=1)
    obs_a, _ = env.reset()
    obs_b, _ = env.reset()
    assert not np.array_equal(obs_a["proprio"], obs_b["proprio"])


def test_step_returns_the_five_tuple_and_terminates_on_success():
    env = GymEnv(PointEnv())
    obs, info = env.reset(seed=0)
    assert env.task is not None and env.task.state_g is not None
    halfway = (env.task.state_g - obs["proprio"]) / 2
    obs, reward, terminated, truncated, info = env.step(halfway)
    assert (reward, terminated, truncated) == (0.0, False, False)
    assert info["metrics"]["goal_distance"] > 0
    obs, reward, terminated, truncated, info = env.step(halfway)
    assert (reward, terminated, truncated) == (1.0, True, False)
    assert info["metrics"]["goal_distance"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(obs["proprio"], env.task.state_g, atol=1e-6)


def test_step_takes_one_action_not_a_block():
    env = GymEnv(PointEnv())
    env.reset(seed=0)
    with pytest.raises(ValueError, match="one env action"):
        env.step(np.zeros((3, STATE_DIM)))


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError, match="reset"):
        GymEnv(PointEnv()).step(np.zeros(STATE_DIM))


def test_no_goal_runs_without_reward_or_termination():
    env = GymEnv(PointEnv(), tasks=None)
    _, info = env.reset(seed=0)
    assert "goal" not in info
    assert env.task is not None and env.task.state_g is None
    for _ in range(3):
        _, reward, terminated, truncated, info = env.step(np.ones(STATE_DIM))
        assert (reward, terminated, truncated) == (0.0, False, False)
        assert "metrics" not in info


def test_fixed_tasks_are_used_in_order_and_wrap_around():
    tasks = [
        Task(state_0=np.array([i, i], dtype=float), state_g=np.array([i + 1, i], dtype=float))
        for i in range(2)
    ]
    env = GymEnv(PointEnv(), tasks=tasks)

    def start(**kwargs: Any) -> float:
        return float(env.reset(**kwargs)[0]["proprio"][0])

    assert [start(seed=0), start(), start()] == [0.0, 1.0, 0.0]  # in order, wrapping
    assert [start(seed=1), start(seed=1)] == [1.0, 1.0]  # the same seed, the same task
    assert start(seed=4) == 0.0  # mod the list's length
    # the goal frame is rendered when a task stores none
    _, info = env.reset(seed=1)
    assert info["goal"]["proprio"].tolist() == [2.0, 1.0]


def test_a_stored_goal_frame_is_shown_verbatim():
    stored: dict[str, np.ndarray] = {
        "visual": np.full((RENDER, RENDER, 3), 7, dtype=np.uint8),
        "proprio": np.zeros(2),
    }
    task = Task(state_0=np.zeros(2), state_g=np.ones(2), goal_obs=stored)
    world = PointEnv()
    env = GymEnv(world, tasks=[task])
    before = world.resets
    _, info = env.reset(seed=0)
    np.testing.assert_array_equal(info["goal"]["visual"], stored["visual"])
    assert world.resets == before + 1  # the goal was not re-rendered


def test_reset_options_take_one_task():
    env = GymEnv(PointEnv())
    task = Task(state_0=np.full(2, 5.0), state_g=np.full(2, 6.0))
    obs, _ = env.reset(seed=0, options={"task": task})
    assert obs["proprio"].tolist() == [5.0, 5.0]
    assert env.task is task
    with pytest.raises(TypeError, match="Task rows"):
        env.reset(seed=0, options={"task": (np.zeros(2), np.ones(2))})


def test_tasks_argument_is_validated():
    with pytest.raises(ValueError, match="random"):
        GymEnv(PointEnv(), tasks="fixed")
    with pytest.raises(ValueError, match="empty"):
        GymEnv(PointEnv(), tasks=[])
    with pytest.raises(TypeError, match="Task rows"):
        GymEnv(PointEnv(), tasks=[np.zeros(2)])  # type: ignore[list-item]


def test_an_env_without_a_goal_sampler_needs_tasks():
    with pytest.raises(ValueError, match=r"random task distribution.*tasks="):
        GymEnv(NoGoalSampler()).reset(seed=0)
    # without a goal the start sampler alone suffices
    GymEnv(NoGoalSampler(), tasks=None).reset(seed=0)
    with pytest.raises(ValueError, match=r"random start distribution.*tasks="):
        GymEnv(NoStartSampler(), tasks=None).reset(seed=0)


def _box(space: Any) -> spaces.Box:
    assert isinstance(space, spaces.Box)
    return space


def test_spaces_come_from_the_frame_and_action_dim():
    env = GymEnv(PointEnv())
    obs_space = env.observation_space
    assert isinstance(obs_space, spaces.Dict)
    assert set(obs_space.spaces) == {"visual", "proprio"}
    assert _box(obs_space["visual"]).shape == (RENDER, RENDER, 3)
    assert _box(obs_space["visual"]).dtype == np.uint8
    assert _box(obs_space["proprio"]).shape == (STATE_DIM,)
    action_space = _box(env.action_space)
    assert action_space.shape == (STATE_DIM,)
    assert np.isinf(action_space.low).all()
    obs, _ = env.reset(seed=0)
    assert obs in obs_space


def test_action_bounds_come_from_the_world_when_it_has_them():
    space = _box(GymEnv(BoundedPointEnv()).action_space)
    np.testing.assert_array_equal(space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(space.high, [1.0, 1.0])


def test_a_world_without_action_dim_is_named():
    with pytest.raises(ValueError, match="NoActionDimEnv has no action_dim"):
        GymEnv(NoActionDimEnv())


def test_passes_the_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(GymEnv(PointEnv()), skip_render_check=True)


def test_render_returns_the_last_frame_under_rgb_array():
    env = GymEnv(PointEnv(), render_mode="rgb_array")
    assert env.render() is None  # nothing observed yet
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(env.render(), obs["visual"])
    obs, *_ = env.step(np.ones(STATE_DIM))
    np.testing.assert_array_equal(env.render(), obs["visual"])
    assert GymEnv(PointEnv()).render() is None
    float_env = GymEnv(FloatFramePointEnv(), render_mode="rgb_array")
    obs, _ = float_env.reset(seed=0)
    frame = float_env.render()
    assert frame is not None and frame.dtype == np.uint8
    np.testing.assert_array_equal(frame, np.rint(obs["visual"]))
    with pytest.raises(ValueError, match="render_mode"):
        GymEnv(PointEnv(), render_mode="human")


def test_render_lays_two_views_side_by_side():
    env = GymEnv(TwoViewPointEnv(), render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    frame = env.render()
    h, w = obs["visual"].shape[:2]
    assert frame is not None and frame.shape == (h, 2 * w, 3)
    np.testing.assert_array_equal(frame[:, :w], obs["visual"][..., :3])
    np.testing.assert_array_equal(frame[:, w:], obs["visual"][..., 3:])


def test_make_builds_the_registered_env_with_a_step_budget():
    env = make("test_gym_point", max_env_steps=2)
    assert isinstance(env, GymEnv)
    assert isinstance(env.world, PointEnv)
    for _ in range(2):  # the count restarts on reset
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(np.zeros(STATE_DIM))
        assert not terminated and truncated is False
        _, _, terminated, truncated, _ = env.step(np.zeros(STATE_DIM))
        assert not terminated and truncated is True
    env.close()


def test_the_step_budget_also_truncates_free_play():
    env = GymEnv(PointEnv(), tasks=None, max_env_steps=1)
    env.reset(seed=0)
    assert env.step(np.zeros(STATE_DIM))[3] is True


@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_the_step_budget_is_validated(budget):
    with pytest.raises(ValueError, match="max_env_steps"):
        GymEnv(PointEnv(), max_env_steps=budget)


def test_terminated_is_a_python_bool():
    env = GymEnv(NumpyVerdictEnv(), tasks=[Task(np.zeros(STATE_DIM), np.ones(STATE_DIM))])
    env.reset(seed=0)
    _, reward, terminated, _, _ = env.step(np.ones(STATE_DIM))
    assert terminated is True and reward == 1.0
    _, _, terminated, _, _ = env.step(np.ones(STATE_DIM))
    assert terminated is False


def test_task_params_reach_every_reset():
    world = ParamEnv()
    task = Task(np.zeros(STATE_DIM), np.ones(STATE_DIM), params={"shape": "L", "door": 2})
    env = GymEnv(world, tasks=[task])
    assert world.params == [{"shape": "L", "door": 2}]  # the reset that sizes the spaces
    env.reset(seed=0)
    env.reset(options={"task": task})
    # each reset renders the goal, then restores the start, both with the task's knobs
    assert world.params[1:] == [{"shape": "L", "door": 2}] * 4


def test_make_closes_the_world_when_the_view_cannot_be_built():
    worlds: list[PointEnv] = []

    def build() -> PointEnv:
        worlds.append(PointEnv())
        return worlds[-1]

    with contextlib.suppress(ValueError):
        register_env("test_gym_point_tracked", build)
    with pytest.raises(ValueError, match="render_mode"):
        make("test_gym_point_tracked", render_mode="human")
    assert worlds and worlds[-1].closed
    with pytest.raises(ValueError, match="max_env_steps"):
        make("test_gym_point_tracked", max_env_steps=0)
    assert len(worlds) == 2 and worlds[-1].closed
    with pytest.raises(ValueError, match="Unknown corruption"):
        make("test_gym_point_tracked", corruption="nope")
    assert len(worlds) == 3 and worlds[-1].closed


def test_make_without_a_budget_never_truncates():
    env = make("test_gym_point", tasks=None)
    assert isinstance(env, GymEnv)
    env.reset(seed=0)
    for _ in range(50):
        assert env.step(np.zeros(STATE_DIM))[3] is False


def test_public_names_resolve_lazily():
    assert jepa_agent.make is make
    assert jepa_agent.GymEnv is GymEnv
    assert jepa_agent.AgentEnv is AgentEnv
    assert jepa_agent.Task is Task
    assert jepa_agent.EvalResult is EvalResult
    assert jepa_agent.register_env is register_env
    assert {"make", "GymEnv", "AgentEnv", "register_env"} <= set(dir(jepa_agent))
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        jepa_agent.nope  # noqa: B018

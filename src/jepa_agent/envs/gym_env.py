"""The gymnasium view of an :class:`~jepa_agent.envs.core.AgentEnv`: one
goal-reaching episode at a time, one action per step.

:class:`GymEnv` is a ``gymnasium.Env`` over any ``AgentEnv``. ``reset`` picks
a task (a random one from the env's own samplers, the next of a fixed list, or
the one passed in ``options``), restores the world to its start and returns
the first frame with the goal frame in ``info["goal"]``. ``step`` runs one
env action, judges the state it lands in against the task's goal with the
env's own ``evaluate``, and returns the gymnasium five-tuple: reward is the
success indicator, ``terminated`` is the per-step verdict. The goal state
stays inside the env; the agent sees frames and verdicts only. This is the
single-episode counterpart of the batched episode in
:mod:`jepa_agent.agents.episode`, which steps a vector env in model currency;
here actions are raw env actions.

:func:`make` is the public entry point (``jepa_agent.make``): it builds the
registered env, wraps it, and applies gymnasium's ``TimeLimit`` when a step
budget is given. ``AgentEnv`` stays buildable on its own through
:func:`jepa_agent.envs.registration.make_env`. This module is the only one
in the package that imports gymnasium for its own API, so it is imported
lazily and never by ``jepa_agent.envs``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from jepa_agent.envs.core import AgentEnv, ObsDict, Task

#: ``tasks="random"``: start and goal from the env's own samplers
RANDOM = "random"

TaskSource = str | Iterable[Task] | None


def _frame(obs: Mapping[str, Any]) -> ObsDict:
    """One frame per key, as plain arrays."""
    return {key: np.asarray(val) for key, val in obs.items()}


def _box_for(arr: np.ndarray) -> spaces.Box:
    """A ``Box`` sized like one frame of ``arr``: pixel bounds for uint8, open otherwise."""
    if arr.dtype == np.uint8:
        return spaces.Box(0, 255, shape=arr.shape, dtype=np.uint8)
    dtype = arr.dtype.type if np.issubdtype(arr.dtype, np.floating) else np.float64
    return spaces.Box(-np.inf, np.inf, shape=arr.shape, dtype=dtype)


class GymEnv(gymnasium.Env):
    """A ``gymnasium.Env`` over one :class:`AgentEnv`.

    Args:
        world: the env to run. Reachable afterwards as :attr:`world`
            (``env.unwrapped.world`` through gymnasium wrappers).
        tasks: where episodes come from. ``"random"`` (the default) draws the
            start and goal from the env's samplers, which every env with a
            random task distribution has; a list of :class:`Task` is used in
            order, wrapping around; ``None`` runs without a goal (no reward,
            never terminates; collection and free play). ``reset`` can also be
            given one task in ``options={"task": ...}``.
        render_mode: gymnasium's rendering switch. ``"rgb_array"`` makes
            :meth:`render` return the last frame's ``visual`` key, which is
            what ``RecordVideo`` and the other recorders call.

    ``observation_space`` and ``action_space`` are built on first access:
    from the world's own spaces when it defines them (PushT), else from the
    frame one reset renders and from ``action_dim``, with ``action_low`` /
    ``action_high`` as bounds when the world has them.
    """

    metadata = {"render_modes": ["rgb_array"]}  # noqa: RUF012 — gymnasium's class attribute

    def __init__(
        self, world: AgentEnv, tasks: TaskSource = RANDOM, render_mode: str | None = None
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        self.render_mode = render_mode
        self._world = world
        self._fixed: list[Task] | None
        if tasks is None or (isinstance(tasks, str) and tasks == RANDOM):
            self._fixed = None
            self._random = tasks is not None
        elif isinstance(tasks, str):
            raise ValueError(f"tasks must be 'random', a list of Task, or None; got {tasks!r}")
        else:
            self._fixed = [self._as_task(t) for t in tasks]
            if not self._fixed:
                raise ValueError("tasks is an empty list; pass 'random', tasks, or None")
            self._random = False
        self._next = 0
        self._task: Task | None = None
        self._last_obs: ObsDict | None = None

    @staticmethod
    def _as_task(task: Any) -> Task:
        if not isinstance(task, Task):
            raise TypeError(f"tasks must hold Task rows, got {type(task).__name__}")
        return task

    @property
    def world(self) -> AgentEnv:
        """The wrapped :class:`AgentEnv`, for state-level work."""
        return self._world

    @property
    def task(self) -> Task | None:
        """The current episode's task (``None`` before the first reset or in free play).
        Its ``state_g`` is privileged: callers that hand frames to an agent keep it out."""
        return self._task

    # -- spaces -------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        """The two spaces are built on first access and then stored as the
        plain attributes gymnasium declares, so constructing the env never
        renders a frame for a caller that never asks."""
        if name == "observation_space":
            self.observation_space = self._build_observation_space()
            return self.observation_space
        if name == "action_space":
            self.action_space = self._build_action_space()
            return self.action_space
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _build_observation_space(self) -> spaces.Dict:
        own = getattr(self._world, "observation_space", None)
        if isinstance(own, spaces.Dict):
            return own
        frame = self._last_obs if self._last_obs is not None else self._probe_frame()
        return spaces.Dict({key: _box_for(np.asarray(val)) for key, val in frame.items()})

    def _build_action_space(self) -> spaces.Box:
        own = getattr(self._world, "action_space", None)
        if isinstance(own, spaces.Box):
            return own
        action_dim = getattr(self._world, "action_dim", None)
        if action_dim is None:
            raise AttributeError(
                f"{type(self._world).__name__} defines neither action_space nor action_dim, "
                "so the gym view cannot size its action space"
            )
        low = getattr(self._world, "action_low", None)
        high = getattr(self._world, "action_high", None)
        if low is None or high is None:
            low, high = -np.inf, np.inf
        shape = (int(action_dim),)
        return spaces.Box(
            np.broadcast_to(np.asarray(low, dtype=np.float64), shape).copy(),
            np.broadcast_to(np.asarray(high, dtype=np.float64), shape).copy(),
            shape=shape,
            dtype=np.float64,
        )

    def _probe_frame(self) -> ObsDict:
        """One rendered frame to size the observation space, from a fixed
        task's start or the env's start sampler (seed 0)."""
        if self._fixed is not None:
            task = self._fixed[0]
        else:
            task = Task(state_0=self._sample_start(0, {}))
        obs, _ = self._world.reset(0, task.state_0, **task.params)
        return _frame(obs)

    # -- tasks --------------------------------------------------------------------

    def _sample_start(self, seed: int, params: Mapping[str, Any]) -> np.ndarray:
        try:
            return self._world.sample_random_start_state(seed, **params)
        except NotImplementedError as exc:
            raise ValueError(
                f"{type(self._world).__name__} has no random start distribution: pass "
                "tasks=[...] with the start states to run"
            ) from exc

    def _sample_task(self, seed: int) -> Task:
        """A random task: the env's own start and goal draws for ``seed``,
        under the constructor's knobs, with the goal frame rendered at the goal."""
        params: dict[str, Any] = {}
        state_0 = self._sample_start(seed, params)
        if not self._random:
            return Task(state_0=state_0, params=params)
        try:
            state_g = self._world.sample_random_goal_state(seed, state_0, **params)
        except NotImplementedError as exc:
            raise ValueError(
                f"{type(self._world).__name__} has no random task distribution: pass "
                "tasks=[...] with the goals to reach, or tasks=None for no goal"
            ) from exc
        obs_g, _ = self._world.reset(seed, state_g, **params)
        return Task(state_0=state_0, state_g=state_g, params=params, goal_obs=_frame(obs_g))

    def _pick_task(self, seed: int, options: Mapping[str, Any] | None) -> Task:
        if options and "task" in options:
            return self._as_task(options["task"])
        if self._fixed is not None:
            task = self._fixed[self._next % len(self._fixed)]
            self._next += 1
            return task
        return self._sample_task(seed)

    # -- gymnasium verbs ----------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[ObsDict, dict[str, Any]]:
        """Start an episode: pick its task, restore the world to the start,
        return the first frame and ``info["goal"]`` (the task's stored goal
        frame, rendered only when absent; no key without a goal). ``seed``
        seeds the task draw and the world; ``None`` draws one from the env's
        RNG, as gymnasium does."""
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else int(self.np_random.integers(2**31 - 1))
        task = self._pick_task(episode_seed, options)
        info: dict[str, Any] = {}
        if task.state_g is not None:
            goal = task.goal_obs
            if goal is None:
                obs_g, _ = self._world.reset(episode_seed, task.state_g, **task.params)
                goal = _frame(obs_g)
            info["goal"] = goal
        obs, _ = self._world.reset(episode_seed, task.state_0, **task.params)
        self._task = task
        self._last_obs = _frame(obs)
        return self._last_obs, info

    def step(self, action: np.ndarray) -> tuple[ObsDict, float, bool, bool, dict[str, Any]]:
        """Run one env action; judge the state it lands in. ``reward`` is the
        success indicator, ``terminated`` the per-step verdict, and
        ``info["metrics"]`` the env's diagnostic metrics; truncation is the
        wrapper's (``TimeLimit``). Without a goal: reward 0, never terminated."""
        if self._task is None:
            raise RuntimeError("step() before reset()")
        action = np.asarray(action)
        if action.ndim != 1:
            raise ValueError(
                f"step() takes one env action of shape (action_dim,), got {action.shape}; "
                "an agent's block is stepped one action at a time"
            )
        obses, states = self._world.step(action[None])
        obs = {key: np.asarray(val)[0] for key, val in obses.items()}
        self._last_obs = obs
        info: dict[str, Any] = {}
        if self._task.state_g is None:
            return obs, 0.0, False, False, info
        result = self._world.evaluate(np.asarray(states)[0], self._task.state_g)
        info["metrics"] = dict(result.metrics)
        success = bool(result.success)
        return obs, float(success), success, False, info

    def render(self) -> np.ndarray | None:
        """The last observation's ``visual`` frame under ``rgb_array``, else ``None``."""
        if self.render_mode != "rgb_array" or self._last_obs is None:
            return None
        return self._last_obs["visual"]

    def close(self) -> None:
        self._world.close()


def make(
    name: str,
    *,
    tasks: TaskSource = RANDOM,
    max_env_steps: int | None = None,
    corruption: str | None = None,
    render_mode: str | None = None,
    **kwargs: Any,
) -> gymnasium.Env:
    """The gym view of the registered env ``name``, built with its constructor
    ``kwargs`` (and the sensor-level ``corruption`` wrapper, as ``make_env``).
    ``max_env_steps`` applies gymnasium's ``TimeLimit``, one step per env
    action, so a ``step`` past the budget truncates; the default is no limit.
    The name differs from the ``max_episode_steps`` constructor knob of the
    ManiSkill, OGBench and Meta-World envs on purpose: that one bounds their
    own sims. Through the wrapper, the ``AgentEnv`` is ``env.unwrapped.world``."""
    from jepa_agent.envs.registration import make_env

    env: gymnasium.Env = GymEnv(
        make_env(name, corruption=corruption, **kwargs), tasks=tasks, render_mode=render_mode
    )
    if max_env_steps is not None:
        from gymnasium.wrappers import TimeLimit

        env = TimeLimit(env, max_episode_steps=int(max_env_steps))
    return env

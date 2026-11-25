"""``GymEnv``: a ``gymnasium.Env`` over one :class:`AgentEnv`, one goal-reaching
episode at a time, one env action per step. ``jepa_agent.make`` builds it.
The batched counterpart is :mod:`jepa_agent.agents.episode`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from jepa_agent.envs.core import AgentEnv, ObsDict, Task


def _box(arr: np.ndarray) -> spaces.Box:
    """A ``Box`` shaped like ``arr``: pixel bounds for uint8, unbounded otherwise."""
    if arr.dtype == np.uint8:
        return spaces.Box(0, 255, shape=arr.shape, dtype=np.uint8)
    dtype = arr.dtype.type if np.issubdtype(arr.dtype, np.floating) else np.float64
    return spaces.Box(-np.inf, np.inf, shape=arr.shape, dtype=dtype)


class GymEnv(gymnasium.Env):
    """A ``gymnasium.Env`` over ``world``.

    ``tasks`` is where episodes come from: ``"random"`` draws start and goal
    from the world's samplers, a list of :class:`Task` is used in order and
    wraps around, ``None`` runs without a goal (no reward, never terminates).
    ``reset(seed=s)`` on a list runs task ``s`` (mod its length), and unseeded
    resets continue from there. ``reset(options={"task": task})`` runs one given
    task. Seeds reach the world's samplers, and several seed numpy's
    ``RandomState`` (below ``2**32``), some after adding to them: keep seeds
    below ``2**31``, the range unseeded resets draw from.
    ``max_env_steps`` truncates an episode after that many env actions.
    The goal state stays inside; the agent sees ``info["goal"]`` and the verdicts.
    """

    metadata = {"render_modes": ["rgb_array"]}  # noqa: RUF012 — gymnasium's class attribute

    def __init__(
        self,
        world: AgentEnv,
        tasks: str | Iterable[Task] | None = "random",
        render_mode: str | None = None,
        max_env_steps: int | None = None,
    ) -> None:
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        if max_env_steps is not None and (
            isinstance(max_env_steps, bool)
            or not isinstance(max_env_steps, int)
            or max_env_steps < 1
        ):
            raise ValueError(f"max_env_steps must be a positive integer, got {max_env_steps!r}")
        self.max_env_steps = max_env_steps
        self._steps = 0
        self.render_mode = render_mode
        self.world = world
        self.task: Task | None = None
        self._tasks: list[Task] | None = None  # the fixed list, else sampled
        self._with_goal = tasks is not None
        if isinstance(tasks, str):
            if tasks != "random":
                raise ValueError(f"tasks must be 'random', a list of Task, or None; got {tasks!r}")
        elif tasks is not None:
            self._tasks = [_task(t) for t in tasks]
            if not self._tasks:
                raise ValueError("tasks is empty")
        self._next = 0
        self._obs: ObsDict | None = None
        self.observation_space, self.action_space = self._spaces()

    def _spaces(self) -> tuple[spaces.Dict, spaces.Box]:
        """Observation space from one frame (a reset to the first task's start);
        action space from ``action_dim``, bounded by the world's ``action_low`` /
        ``action_high`` when it has them. A world's own gym spaces are not
        reused: PushT's sim space is absolute positions, its actions are offsets."""
        task = self._tasks[0] if self._tasks else self._sample(0)
        obs, _ = self.world.reset(0, task.state_0, **task.params)
        obs_space = spaces.Dict({key: _box(np.asarray(val)) for key, val in obs.items()})
        dim = getattr(self.world, "action_dim", None)  # not an AgentEnv attribute
        if dim is None:
            raise ValueError(
                f"{type(self.world).__name__} has no action_dim; "
                "GymEnv sizes its action space from it"
            )
        dim = int(dim)
        low = np.broadcast_to(getattr(self.world, "action_low", -np.inf), (dim,))
        high = np.broadcast_to(getattr(self.world, "action_high", np.inf), (dim,))
        return obs_space, spaces.Box(low.astype(np.float64), high.astype(np.float64))

    def _sample(self, seed: int) -> Task:
        """A random task from the world's samplers; the goal frame rendered at the goal."""
        try:
            state_0 = self.world.sample_random_start_state(seed)
            if not self._with_goal:
                return Task(state_0)
            state_g = self.world.sample_random_goal_state(seed, state_0)
        except NotImplementedError as exc:
            raise ValueError(f"{exc}; pass tasks=[...] with the tasks to run") from exc
        obs_g, _ = self.world.reset(seed, state_g)
        return Task(state_0, state_g, goal_obs=obs_g)

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[ObsDict, dict[str, Any]]:
        super().reset(seed=seed)
        explicit_seed = seed is not None
        if seed is None:
            seed = int(self.np_random.integers(2**31 - 1))
        if options and "task" in options:
            task = _task(options["task"])
        elif self._tasks:
            if explicit_seed:  # the same seed runs the same task
                self._next = seed
            task = self._tasks[self._next % len(self._tasks)]
            self._next += 1
        else:
            task = self._sample(seed)
        info: dict[str, Any] = {}
        if task.state_g is not None:
            goal = task.goal_obs
            if goal is None:  # a stored frame is kept; a re-render need not match it
                goal, _ = self.world.reset(seed, task.state_g, **task.params)
            info["goal"] = goal
        self._obs, _ = self.world.reset(seed, task.state_0, **task.params)
        self.task = task
        self._steps = 0
        return self._obs, info

    def step(self, action: np.ndarray) -> tuple[ObsDict, float, bool, bool, dict[str, Any]]:
        """One env action. Reward is the success indicator, ``terminated`` the
        verdict at this step, ``truncated`` whether ``max_env_steps`` is reached,
        ``info["metrics"]`` the env's diagnostics."""
        if self.task is None:
            raise RuntimeError("step() before reset()")
        action = np.asarray(action)
        if action.ndim != 1:
            raise ValueError(f"step() takes one env action (action_dim,), got {action.shape}")
        obses, states = self.world.step(action[None])
        self._obs = {key: np.asarray(val)[0] for key, val in obses.items()}
        self._steps += 1
        truncated = self.max_env_steps is not None and self._steps >= self.max_env_steps
        if self.task.state_g is None:
            return self._obs, 0.0, False, truncated, {}
        result = self.world.evaluate(np.asarray(states)[0], self.task.state_g)
        success = bool(result.success)  # gymnasium wants a Python bool, not np.bool_
        return self._obs, float(success), success, truncated, {"metrics": result.metrics}

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array" and self._obs is not None:
            frame = np.asarray(self._obs["visual"])
            if frame.dtype != np.uint8:  # TwoRoom's frames are float32 in [0, 255]
                frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
            if frame.shape[-1] > 3 and frame.shape[-1] % 3 == 0:  # RGB views side by side
                frame = np.concatenate(np.split(frame, frame.shape[-1] // 3, axis=-1), axis=1)
            return frame
        return None

    def close(self) -> None:
        self.world.close()


def _task(task: Any) -> Task:
    if not isinstance(task, Task):
        raise TypeError(f"tasks must hold Task rows, got {type(task).__name__}")
    return task


def make(
    name: str,
    *,
    tasks: str | Iterable[Task] | None = "random",
    max_env_steps: int | None = None,
    corruption: str | None = None,
    render_mode: str | None = None,
    **kwargs: Any,
) -> GymEnv:
    """The gym view of the registered env ``name`` built with ``kwargs``;
    ``max_env_steps`` truncates episodes after that many env actions (no limit
    by default). The ``AgentEnv`` is ``env.world``."""
    from jepa_agent.envs.registration import make_env

    world = make_env(name, corruption=corruption, **kwargs)
    try:
        return GymEnv(world, tasks, render_mode, max_env_steps)
    except Exception:
        world.close()
        raise

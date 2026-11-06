"""Core environment interface: the contract between the episode/eval layer and envs.

Design rationale and porting notes: docs/design/envs.md.

Boundary rule: numpy in, numpy out — torch tensors never cross the env boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ObsDict = dict[str, np.ndarray]
"""Observation dict (e.g. {"visual": ..., "proprio": ...}). Single-frame when returned
by ``reset``; stacked along a leading time axis by ``step``."""


@dataclass(frozen=True)
class EvalResult:
    """Outcome of judging one state under an env's bound task."""

    success: bool
    metrics: dict[str, float]


@dataclass(frozen=True)
class Task:
    """One goal-reaching task: where an episode starts, under which world
    settings, and what it must reach. The row form of a planning run's
    ``TaskSpec`` (:meth:`jepa_agent.planning.tasks.TaskSpec.rows`), and what
    :class:`~jepa_agent.envs.gym_env.GymEnv` runs one episode of.

    ``goal_obs`` is the frame the sim emitted at ``state_g`` when the task was
    made, kept because a re-render need not reproduce it (PushT ticks physics
    on reset); the gym env shows it as the goal and renders one only when it
    is absent. ``state_g`` is privileged: the env judges states against it,
    and the agent never sees it. A task without ``state_g`` has no goal to
    judge (free play, data collection).
    """

    state_0: np.ndarray
    """(S,) the start state, restored with ``env.reset(seed, state_0, **params)``."""

    state_g: np.ndarray | None = None
    """(S,) the goal state the env judges against, or ``None`` for no goal."""

    params: Mapping[str, Any] = field(default_factory=dict)
    """Per-episode env knobs for ``reset`` (a PushT block shape, a TwoRoom layout)."""

    goal_obs: ObsDict | None = None
    """Single-frame observation of the goal, per key, when it was stored."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_0", np.asarray(self.state_0))
        if self.state_g is not None:
            state_g = np.asarray(self.state_g)
            if state_g.shape != self.state_0.shape:
                raise ValueError(f"state_g {state_g.shape} must match state_0 {self.state_0.shape}")
            object.__setattr__(self, "state_g", state_g)
        object.__setattr__(self, "params", dict(self.params))


@dataclass
class Feedback:
    """One executed block as a transition record: what the agent's ``adapt``
    consumes after each replan.

    Built by :meth:`~jepa_agent.agents.episode.BatchEpisode.step`, never by an
    env. Agent-visible, so only agent-legitimate signals ride on it: the
    executed actions, sensor obs channels, and the task's success verdicts.
    States, rewards, and infos NEVER — the JEPA world models are reward-free,
    so rewards stay inside the env until a task or model needs them
    (docs/tbd.md).
    """

    obs: ObsDict
    """(n, T + 1, ...) env-stride frames per key for ``T`` executed env actions,
    INCLUDING the frame acted on."""

    success: np.ndarray
    """(n, T) the env's verdict at every env step of the block, as evaluated.
    Which of them count as a reach is the episode's ``success_check`` (the
    block end by default, or every step); the episode owns that and the
    stickiness across blocks."""

    executed: Any
    """(n, T_fs, action_dim) ``torch.Tensor`` of the frameskip actions that ran
    — the agent's half of the transition, in model currency. Typed ``Any``
    because the env layer is torch-free by design."""

    episode_idx: np.ndarray
    """(n,) which of the batch's B episodes each leading-axis entry is: the
    episodes still live at this replan. Finished ones execute the no-op and
    produce no transition."""


class AgentEnv(ABC):
    """One environment: a world (a sim behind ``reset`` / ``step``) and how to
    judge a state under a task (``evaluate``). Numpy in, numpy out.

    The env remembers nothing about an episode. The episode holds the tasks,
    calls ``step`` and ``evaluate(state, task)``, and hands the agent a
    :class:`Feedback`; privileged state never crosses that seam. ``evaluate``
    must not need the simulator, so criterion tests and reward callbacks can
    score stored states without booting one.
    """

    @abstractmethod
    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        """Restore the sim to a controlled state; return the initial (obs, state).
        An env with per-episode knobs (PushT's
        block shape, TwoRoom's wall and door) takes them as keyword-only
        arguments here: a knob given overrides the constructor value for this
        episode, a knob left out reverts to it, an unknown knob is a
        ``TypeError``."""

    @abstractmethod
    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        """Advance the live sim by ``actions`` (T, action_dim); return T frames
        and T states, each stacked along a leading time axis."""

    @abstractmethod
    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        """Judge one state under ``task``: this env's success criterion (a
        science constant, see docs/envs/) plus its diagnostic metrics. Pure and
        simulator-free; nothing is remembered between calls. ``task`` is what
        this env judges against, the privileged twin of the agent-side
        ``Goal``: a goal state for the envs here, an instruction or image for a
        future task env. A goal-state env raises ``TypeError`` on ``None``."""

    def measure(self, state: np.ndarray, task: Any) -> dict[str, np.ndarray]:
        """This env's named measures of ``(*, S)`` states against ``task``, each
        ``(*)``, in the env's own units. Opt-in; the default raises. Every env
        that opts in reports ``"goal_distance"``, how far the state is from the
        task's goal (a maze answers with the path around its walls). It is a
        measure, not the success test, and need not agree with :meth:`evaluate`
        at its threshold: PointMaze judges success by the straight line, and
        PushT's success also needs the block's rotation. The other keys are the
        env's own (PushT: the block's distance and rotation to its goal pose, and
        whether the agent touches the block). A measure may depend on the
        episode's knobs as the last :meth:`reset` left them (PushT's contact uses
        the block shape), so a caller judging recorded segments resets to each
        segment's start and params first. Measures serve task construction
        (hard-goal margins) and dataset reports, not the per-step success test,
        so they may cost more than :meth:`evaluate`."""
        raise NotImplementedError(f"{type(self).__name__} has no measures")

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """A random start state, drawn from ``seed``; opt-in — envs without a
        random start distribution keep this default and raise. An env whose
        distribution depends on per-episode knobs takes them keyword-only, the
        same knobs as :meth:`reset` (TwoRoom samples across the episode's wall);
        the vector env passes each member's params."""
        raise NotImplementedError(f"{type(self).__name__} has no random start distribution")

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """A random goal state for an episode starting at ``start_state``, drawn
        from ``seed``; opt-in. The start is passed because a task may couple the
        two (a goal in the other room, a goal marker that lives in the start's
        world); envs whose goals are independent ignore it."""
        raise NotImplementedError(f"{type(self).__name__} has no random task distribution")

    def close(self) -> None:  # noqa: B027 — a deliberate no-op default, not a forgotten override
        """Release simulator resources; a no-op unless overridden."""


def stack_obs_dicts(dcts: Sequence[Mapping[str, np.ndarray]]) -> ObsDict:
    """Stack per-step obs dicts into one dict of (T, ...) arrays.

    Keys are taken from the first dict and must be present in all of them.
    """
    if not dcts:
        raise ValueError("cannot stack an empty sequence of obs dicts")
    return {key: np.stack([np.asarray(dct[key]) for dct in dcts]) for key in dcts[0]}

"""The agent interface: the acting entity, as a set of verbs.

An agent's behavior in the episode loop **observe -> plan (optional) ->
execute -> adapt (optional)** is expressed through its verbs: ``reset``
begins episodes toward a goal, ``act`` chooses the next replan's actions (the
plan step for planner-backed agents, a forward pass for policies), ``adapt``
learns from execution feedback, and ``should_stop`` allows self-termination.
The loop itself is :func:`~jepa_agent.agents.episode.run_episode` — a
stateless driver the evaluation layer calls; agents never sequence it.

Agents act in frameskip actions (fs actions): ``frameskip`` consecutive env
actions flattened into one normalized vector (``action_dim = env_action_dim *
frameskip``) — see the time-scales and unit-naming glossary in
docs/design/agents.md. Execution goes through the episode, which steps the
env (:class:`~jepa_agent.envs.core.AgentEnv`: the sim and the bound goal)
and scores every state with it — agents have the authority to act but see
only frames and verdicts, never env state.

Design: docs/design/agents.md.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from jepa_agent.agents.adaptation import Adaptation, NullAdaptation
from jepa_agent.agents.episode import EpisodeView
from jepa_agent.envs.core import Feedback, ObsDict


class Goal:
    """Marker base for goal formats. Goals are format-open: a new format is a
    new frozen dataclass, never a protocol change. Agents declare which
    formats they accept by raising ``TypeError`` on the rest (mirroring envs
    rejecting unsupported shift axes)."""

    def select(self, episode_idx: np.ndarray) -> "Goal":
        """The goal for a subset of the batch (the episodes in view at ``act``).
        Batch-free goals — one instruction shared by every episode — are their
        own selection; batched formats override to index themselves."""
        return self


@dataclass(frozen=True)
class ObsGoal(Goal):
    """Reach a state that looks like ``obs`` — the classic goal observation,
    ``(B, 1, ...)`` per key."""

    obs: ObsDict

    def select(self, episode_idx: np.ndarray) -> "ObsGoal":
        return ObsGoal({key: np.asarray(val)[episode_idx] for key, val in self.obs.items()})


@dataclass(frozen=True)
class TextGoal(Goal):
    """A natural-language instruction, for language-conditioned agents."""

    text: str


@dataclass(frozen=True)
class Context:
    """What an agent conditions on: observable history at the fs stride.

    Frames come with the actions between them because ``wm.rollout`` pairs
    each seed frame with the action taken at it; ``k = 0`` is single-frame
    conditioning. Latent or recurrent belief stays private to the agent."""

    obs: ObsDict
    """(B, k+1, ...) per key: frames, oldest first."""

    actions: torch.Tensor
    """(B, k, action_dim) executed fs actions between the frames."""

    @classmethod
    def from_view(cls, view: EpisodeView, n_context_fs_actions: int) -> "Context":
        """The current frame plus the last ``n_context_fs_actions`` of
        history, truncated at the episode start."""
        k = min(n_context_fs_actions, view.num_fs_actions)
        return cls(
            obs={key: val[:, -(k + 1) :] for key, val in view.observed.items()},
            actions=view.executed[:, view.num_fs_actions - k :],
        )


class BaseAgent(ABC):
    """The verb surface every agent implements; the loop lives in
    :func:`~jepa_agent.agents.episode.run_episode`, never here."""

    def __init__(self, n_taken_fs_actions: int, adaptation: Adaptation | None = None) -> None:
        if n_taken_fs_actions < 1:
            raise ValueError(f"n_taken_fs_actions must be >= 1, got {n_taken_fs_actions}")
        #: frameskip actions executed per replan (= per act() call)
        self.n_taken_fs_actions = n_taken_fs_actions
        self.adaptation: Adaptation = adaptation if adaptation is not None else NullAdaptation()

    @abstractmethod
    def act(self, view: EpisodeView) -> torch.Tensor:
        """One replan's decision for the episodes in view: the next
        ``(len(view.episode_idx), n_taken_fs_actions, action_dim)`` frameskip
        actions, detached.

        The driver passes the live episodes (``episode.active``), so finished
        episodes are never planned for; ``view.episode_idx`` says which of
        the full batch these are (per-episode agent state, like a planner's
        warm-start memo, indexes by it). The view exposes
        ``last_obs`` (reactive agents read only this) and the ground truth for
        history-conditioned agents (``observed`` / ``executed``) — each agent
        should be explicit about what it reads. Eval bookkeeping (``done``,
        ``fs_actions_to_success``, ``logs``) is not in view. The 'plan' step
        for planner-backed agents; a forward pass for policies."""

    def reset(self, goal: Goal | None) -> None:
        """Begin fresh episodes: store the goal and reset episode state.
        ``goal`` is what the agent is shown, or ``None`` for an agent that
        needs no target (a fixed-task policy, an exploration agent). The
        default body starts the adaptation's episode scope; subclasses extend
        via ``super().reset(goal)`` and raise ``TypeError`` on goal formats
        they don't support, ``None`` included."""
        self.adaptation.begin_episode()

    def adapt(self, feedback: Feedback) -> dict[str, Any] | None:
        """The agent's learning step, after each replan, from the transition
        record: ``feedback.executed`` is what actually ran (finished episodes masked),
        ``feedback.obs`` / ``success`` the env's response.
        Default: delegate to the composed adaptation strategy (no-op for
        :class:`NullAdaptation`). Override for bespoke learning rules."""
        return self.adaptation.on_feedback(feedback)

    def should_stop(self) -> bool:
        """Optional self-termination (e.g. a policy's confidence); the loop
        also ends when every episode has succeeded or the caller's replan
        budget runs out."""
        return False

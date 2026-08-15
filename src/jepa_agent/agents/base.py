"""The agent interface: the acting entity that owns the episode loop.

An agent runs **observe -> plan (optional) -> execute (optional) -> adapt
(optional)** itself — :meth:`BaseAgent.rollout` is the single implementation
of that loop, and ``reset`` / ``act`` / ``adapt`` are the verbs subclasses
override. Planner-backed agents plan inside ``act``; reactive policies make
it a forward pass; test-time learning is the ``adapt`` verb, backed by a
composable :class:`~jepa_agent.agents.adaptation.Adaptation` strategy.

Agents work at the model stride: one action is a frameskip-flattened block of
env actions (``action_dim = raw_action_dim * frameskip``), normalized like
the training data. Execution goes through an
:class:`~jepa_agent.agents.executor.Executor`, which holds everything
privileged (env, seeds, goal states, success predicates) — agents have the
authority to execute but no visibility into env state.

Design: docs/design/agents.md.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from jepa_agent.agents.adaptation import Adaptation, NullAdaptation
from jepa_agent.agents.executor import Executor, Feedback
from jepa_agent.envs.core import ObsDict


class Goal:
    """Marker base for goal formats. Goals are format-open: a new format is a
    new frozen dataclass, never a protocol change. Agents declare which
    formats they accept by raising ``TypeError`` on the rest (mirroring envs
    rejecting unsupported shift axes)."""


@dataclass(frozen=True)
class ObsGoal(Goal):
    """Reach a state that looks like ``obs`` — the classic goal observation,
    ``(B, 1, ...)`` per key."""

    obs: ObsDict


@dataclass(frozen=True)
class TextGoal(Goal):
    """A natural-language instruction, for language-conditioned agents."""

    text: str


@dataclass
class EpisodeResult:
    """What :meth:`BaseAgent.rollout` returns; the evaluation layer's scoring
    contract."""

    actions: torch.Tensor
    """(B, T, action_dim) executed actions, normalized, model stride."""

    action_len: np.ndarray
    """(B,) steps until success; ``np.inf`` where the episode never succeeded."""

    logs: list[dict[str, Any]] = field(default_factory=list)
    """Per-chunk logs (planning/adaptation metrics, timing), one dict per chunk."""


class BaseAgent(ABC):
    """Owns the episode loop; subclasses override the verbs, never the loop.

    Verbs:
        - :meth:`reset` — begin fresh episodes toward a goal.
        - :meth:`act` — choose the next action chunk (abstract).
        - :meth:`adapt` — learn from executed-chunk feedback; the default
          delegates to the composed :class:`Adaptation` strategy.
        - :meth:`should_stop` — optional self-termination.
    """

    def __init__(
        self,
        chunk_len: int,
        adaptation: Adaptation | None = None,
        max_chunks: int | None = None,
    ) -> None:
        self.chunk_len = chunk_len
        self.adaptation: Adaptation = adaptation if adaptation is not None else NullAdaptation()
        self.max_chunks = max_chunks

    def rollout(self, executor: Executor, obs_0: ObsDict, goal: Goal) -> EpisodeResult:
        """Run a batch of episodes toward ``goal``: the observe -> act ->
        execute -> adapt loop. Final — the loop is sequenced here and only
        here; vary behavior through the verbs."""
        self.reset(goal)
        obs = obs_0
        executed: list[torch.Tensor] = []
        logs: list[dict[str, Any]] = []
        step = 0
        while not executor.finished() and not self.should_stop():
            if self.max_chunks is not None and step >= self.max_chunks:
                break
            chunk = self.act(obs)
            feedback = executor.execute(chunk)
            adapt_logs = self.adapt(chunk, feedback)
            executed.append(feedback.actions)
            logs.append({"step": step + 1, **(adapt_logs or {})})
            obs = {k: v[:, -1:] for k, v in feedback.obs.items()}
            step += 1
        return EpisodeResult(
            actions=torch.cat(executed, dim=1),
            action_len=executor.action_len(),
            logs=logs,
        )

    # -- verbs -----------------------------------------------------------

    @abstractmethod
    def act(self, obs: ObsDict) -> torch.Tensor:
        """Current obs ``(B, 1, ...)`` -> ``(B, chunk_len, action_dim)``
        actions, detached. The 'plan' step for planner-backed agents; a
        forward pass for policies."""

    def reset(self, goal: Goal) -> None:
        """Begin fresh episodes: store the goal and reset episode state.
        The default body starts the adaptation's episode scope; subclasses
        extend via ``super().reset(goal)``. Raises ``TypeError`` on
        unsupported goal formats."""
        self.adaptation.begin_episode()

    def adapt(self, chunk: torch.Tensor, feedback: Feedback) -> dict[str, Any] | None:
        """The agent's learning step, after each executed chunk. Default:
        delegate to the composed adaptation strategy (no-op for
        :class:`NullAdaptation`). Override for bespoke learning rules."""
        return self.adaptation.on_feedback(chunk, feedback)

    def should_stop(self) -> bool:
        """Optional self-termination (e.g. a policy's confidence); the loop
        also ends when the executor reports all episodes finished."""
        return False

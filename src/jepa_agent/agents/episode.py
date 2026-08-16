"""The episode: explicit loop state, and the driver that alternates the verbs.

Three words for three things: the world model *imagines* (``wm.rollout``,
inside ``act``), the executor *executes* one chunk, and :func:`run_episode`
alternates them. The loop has no state of its own — state lives in the
:class:`BatchEpisode` (what the agent produced and already saw), the agent
(its verbs' internals), and the executor (everything privileged) — so the
driver is a module-level function, not a method on any class.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from jepa_agent.envs.core import ObsDict

if TYPE_CHECKING:
    from jepa_agent.agents.base import BaseAgent, Goal
    from jepa_agent.agents.executor import Executor


@dataclass
class Feedback:
    """Execution result for one chunk — transient, consumed by ``adapt``."""

    obs: ObsDict
    """Env-stride observation segment for the executed chunk:
    ``n_taken_actions * frameskip + 1`` frames per key, including the frame the
    agent acted on. In stochastic envs a replay-based executor's early frames
    may differ across chunks."""

    actions: torch.Tensor
    """(B, n_taken_actions, action_dim) actions actually executed — the agent's
    chunk with already-done rows overwritten so the env runs its no-op (the
    env-space ZERO action). Recorded in normalized space like every action, so
    the stored value is ``normalize(0_env) = -mean/std`` — not the
    normalized-space zero tensor. Anything else would break replay:
    ``denormalize(episode.executed)`` must equal exactly what the env ran."""

    done: np.ndarray
    """(B,) bool — episodes finished (success), cumulative; computed inside
    the executor."""

    step: int
    """0-based replan-round index within the episode."""


class BatchEpisode:
    """The loop's state, agent-visible: executed actions at the model stride,
    done flags, and the latest observation.

    Everything here is data the agent produced or already saw — the privilege
    boundary is unchanged. The action buffer is preallocated at
    ``(B, max_replans * n_taken_actions, action_dim)`` and index-written per chunk;
    :attr:`executed` hands out views. Obs retention is deliberately minimal:
    the last frame only — env-stride visual history is expensive and belongs
    to executor-side recording, not the episode.
    """

    def __init__(
        self,
        obs_0: ObsDict,
        *,
        max_replans: int,
        n_taken_actions: int,
        action_dim: int,
    ) -> None:
        batch = next(iter(obs_0.values())).shape[0]
        #: actions executed per replan round
        self.n_taken_actions = n_taken_actions
        self.actions = torch.zeros(batch, max_replans * n_taken_actions, action_dim)
        self.done = np.zeros(batch, dtype=bool)
        self.action_len = np.full(batch, np.inf)
        """(B,) model-stride steps until success (np.inf where not reached) —
        derived here from the done flips, not part of the executor surface."""
        self.step = 0
        """Replan rounds executed so far."""
        self.last_obs: ObsDict = obs_0
        """(B, 1, ...) per key: the most recent env observation."""
        self.logs: list[dict[str, Any]] = []
        """One dict per executed chunk (planning/adaptation metrics)."""

    @property
    def executed(self) -> torch.Tensor:
        """(B, step * n_taken_actions, action_dim) view of the executed prefix."""
        return self.actions[:, : self.step * self.n_taken_actions]

    def record(self, feedback: Feedback) -> None:
        """Append one executed chunk: write the action buffer, update done /
        action_len bookkeeping, and keep the segment's last frame."""
        start = self.step * self.n_taken_actions
        self.actions[:, start : start + self.n_taken_actions] = feedback.actions
        newly_done = feedback.done & ~self.done
        self.action_len[newly_done] = (self.step + 1) * self.n_taken_actions
        self.done = feedback.done.copy()
        self.last_obs = {k: v[:, -1:] for k, v in feedback.obs.items()}
        self.step += 1


def run_episode(
    agent: "BaseAgent",
    executor: "Executor",
    obs_0: ObsDict,
    goal: "Goal",
    max_replans: int,
) -> BatchEpisode:
    """Drive a batch of goal-reaching episodes: reset, then alternate
    act -> execute -> adapt until the executor reports all episodes done, the
    agent stops itself, or the ``max_replans`` eval budget runs out.

    ``max_replans`` is the caller's budget (an evaluation-protocol fact), not
    an agent property. Returns the final episode; the evaluation layer
    summarizes it.
    """
    agent.reset(goal)
    episode = BatchEpisode(
        obs_0,
        max_replans=max_replans,
        n_taken_actions=agent.n_taken_actions,
        action_dim=executor.action_dim,
    )
    while episode.step < max_replans and not executor.finished() and not agent.should_stop():
        chunk = agent.act(episode)
        feedback = executor.execute(episode, chunk)
        episode.record(feedback)
        adapt_logs = agent.adapt(chunk, feedback)
        episode.logs.append({"step": episode.step, **(adapt_logs or {})})
    return episode

"""The execution boundary between agents and environments.

An :class:`Executor` is what an agent acts *through*: it takes one replan's
``n_taken_fs_actions`` normalized frameskip actions, steps
(or replays) the environment, scores
success internally, and returns observations plus done flags. All privileged
state — the env handle, seeds, goal states, success predicates, recording —
lives inside implementations, so "the policy sees only observations" is
structural. Only the universal execution verbs are on the protocol; protocol
metrics (steps-to-success and the like) are derived in the episode.

Implementations are evaluation-protocol specific and land separately: a
replay-based executor for the paper protocol (each replan re-simulates the
episode's executed prefix, read from the :class:`BatchEpisode`, from the
episode start), an incremental executor for online control later. Agents
never change across them.
"""

from typing import Protocol, runtime_checkable

import torch

from jepa_agent.agents.episode import BatchEpisode, Feedback


@runtime_checkable
class Executor(Protocol):
    """Steps the environment on the agent's behalf; owns all privileged state."""

    frameskip: int
    """Env steps per frameskip action (the integer ratio)."""

    action_dim: int
    """Frameskip-action dim (= env action dim * frameskip)."""

    def execute(self, episode: BatchEpisode, proposed: torch.Tensor) -> Feedback:
        """Execute one replan's ``(B, n_taken_fs_actions, action_dim)``
        normalized actions: overwrite already-done rows so the env runs its no-op — the
        env-space zero action, which in the normalized record is
        ``normalize(0_env)``, not the zero tensor — then denormalize, unflatten
        the frameskip, step the env (or replay ``episode.executed`` plus the
        new actions from the episode start), score success, record artifacts."""
        ...

    def finished(self) -> bool:
        """True when every episode in the batch is done."""
        ...

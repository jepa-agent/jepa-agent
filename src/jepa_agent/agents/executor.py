"""The execution boundary between agents and environments.

An :class:`Executor` is what an agent acts *through*, and it speaks the env's
currency: ``execute`` takes one replan's raw env-stride actions — already
masked to the env no-op on done rows and denormalized by the driver through
the :class:`~jepa_agent.action_space.ActionSpaceSpec` — steps (or replays)
the environment, scores success internally, and returns observations plus
done flags. Numpy in, numpy out, like the env boundary itself. All
privileged state — the env handle, seeds, goal states, success predicates,
recording — lives inside implementations, so "the policy sees only
observations" is structural. Only the universal execution verbs are on the
protocol; protocol metrics (``fs_actions_to_success`` and the like) are
derived in the episode.

Implementations are evaluation-protocol specific and land separately: a
replay-based executor for the paper protocol (each replan re-simulates the
episode from the start, using the env-native mirror of the episode's record
— a pure function of it, since the driver's ``spec.to_env`` is
deterministic), an incremental executor for online control later. Agents
never change across them.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from jepa_agent.agents.episode import Feedback


@runtime_checkable
class Executor(Protocol):
    """Steps the environment on the agent's behalf; owns all privileged state."""

    def execute(self, env_actions: np.ndarray) -> Feedback:
        """Execute one replan's ``(B, n_taken_fs_actions * frameskip,
        env_action_dim)`` raw env actions: step the env (or replay from the
        episode start), score success, record artifacts."""
        ...

    def finished(self) -> bool:
        """True when every episode in the batch is done."""
        ...

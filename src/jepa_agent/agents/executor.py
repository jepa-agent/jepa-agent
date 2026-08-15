"""The execution boundary between agents and environments.

An :class:`Executor` is what an agent is handed to act *through*: it takes
normalized model-stride action chunks, steps (or replays) the environment,
scores success internally, and returns observations plus done flags. All
privileged state — the env handle, seeds, goal states, success predicates,
recording — lives inside implementations, so "the policy sees only
observations" is structural.

Implementations are evaluation-protocol specific and land separately: a
replay-based executor for the paper protocol (each chunk re-simulates the
cumulative action prefix from the episode start), an incremental executor for
online control later. Agents never change across them.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from jepa_agent.envs.core import ObsDict


@dataclass
class Feedback:
    """Execution result for one chunk."""

    obs: ObsDict
    """Env-stride observation segment for the executed chunk:
    ``chunk_len * frameskip + 1`` frames per key, including the frame the
    agent acted on."""

    actions: torch.Tensor
    """(B, chunk_len, action_dim) actions actually executed — the agent's
    chunk with already-done rows masked to the env zero action."""

    done: np.ndarray
    """(B,) bool — episodes finished (success), cumulative."""

    step: int
    """0-based chunk index within the episode."""


@runtime_checkable
class Executor(Protocol):
    """Steps the environment on the agent's behalf; owns all privileged state."""

    frameskip: int
    """Env steps per model-stride action."""

    action_dim: int
    """Model-stride action dim (= raw env action dim * frameskip)."""

    def execute(self, chunk: torch.Tensor) -> Feedback:
        """Execute ``(B, chunk_len, action_dim)`` normalized actions: mask
        already-done rows to the env zero action, denormalize, unflatten the
        frameskip, step or replay the env, score success, record artifacts."""
        ...

    def finished(self) -> bool:
        """True when every episode in the batch is done."""
        ...

    def action_len(self) -> np.ndarray:
        """(B,) model-stride steps until each episode succeeded; ``np.inf``
        where it has not (the planner-contract success bookkeeping)."""
        ...

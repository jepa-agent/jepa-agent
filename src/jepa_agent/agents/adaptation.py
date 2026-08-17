"""Test-time adaptation as a strategy behind the agent's ``adapt`` verb.

``adapt`` is something the agent does; an :class:`Adaptation` is one way of
doing it. Keeping the strategy composable lets the same adaptation (e.g.
AdaJEPA's replay-buffer finetuning) plug into any agent — planner-backed or
policy — without inheritance. Continual-learning variants are new
implementations: a never-reset learner is a ``begin_episode`` that
deliberately keeps its state.

Batch semantics: a strategy sees the episode's *pooled* batch feedback. The
AdaJEPA paper protocol adapts each trajectory independently — that is a
driver-level choice (batch-1 episodes per task), not a strategy feature.

The AdaJEPA implementation (wrapping the existing
:class:`~jepa_agent.planning.adajepa.tta.AdaJEPATrainer` with its replay
buffer and finetune cadence) lands with the migration that moves the MPC
planners onto agents.
"""

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from jepa_agent.agents.episode import Feedback


@runtime_checkable
class Adaptation(Protocol):
    """Consumes per-replan execution feedback; may update model weights in place."""

    def begin_episode(self) -> None:
        """Episode boundary: restore pre-adaptation weights and clear
        feedback state — or deliberately keep it (continual learning)."""
        ...

    def on_feedback(
        self, proposed: torch.Tensor, executed: torch.Tensor, feedback: "Feedback"
    ) -> dict[str, Any] | None:
        """Learn from one replan: what the agent proposed, the fs actions
        that actually ran (done rows masked), and the env's response
        (``feedback.obs`` is the executed ground truth); returns optional
        logs."""
        ...


class NullAdaptation:
    """The default no-op strategy: a frozen agent runs the identical loop."""

    def begin_episode(self) -> None:
        pass

    def on_feedback(
        self, proposed: torch.Tensor, executed: torch.Tensor, feedback: "Feedback"
    ) -> dict[str, Any] | None:
        return None

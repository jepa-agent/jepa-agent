"""Test-time adaptation as a strategy behind the agent's ``adapt`` verb.

``adapt`` is something the agent does; an :class:`Adaptation` is one way of
doing it. Keeping the strategy composable lets the same adaptation (e.g.
AdaJEPA's replay-buffer finetuning) plug into any agent — planner-backed or
policy — without inheritance. Continual-learning variants are new
implementations: a never-reset learner is a ``begin_episode`` that
deliberately keeps its state. :class:`NullAdaptation` spells out "no
adaptation": a frozen agent runs the identical loop.

Batch semantics: a strategy sees the episode's *pooled* batch feedback. The
AdaJEPA paper protocol adapts each trajectory independently — that is a
driver-level choice (batch-1 episodes per task), not a strategy feature.

The AdaJEPA implementation is :class:`~jepa_agent.agents.adajepa.AdaJEPAAdaptation`
(a replay buffer and finetune cadence around
:class:`~jepa_agent.agents.adajepa.AdaJEPATrainer`).
"""

from abc import ABC, abstractmethod
from typing import Any

from jepa_agent.envs.core import Feedback


class Adaptation(ABC):
    """Consumes per-replan execution feedback; may update model weights in place."""

    @abstractmethod
    def begin_episode(self) -> None:
        """Episode boundary: restore pre-adaptation weights and clear
        feedback state — or deliberately keep it (continual learning)."""

    @abstractmethod
    def on_feedback(self, feedback: Feedback) -> dict[str, Any] | None:
        """Learn from one replan's transition record: ``feedback.executed`` is
        the fs actions that actually ran (finished episodes masked), ``feedback.obs``
        the executed ground truth. Strategies count their own replans for
        cadence, reset in ``begin_episode``. Returns optional logs."""


class NullAdaptation(Adaptation):
    """No adaptation, spelled out: the frozen agent's default strategy."""

    def begin_episode(self) -> None:
        pass

    def on_feedback(self, feedback: Feedback) -> dict[str, Any] | None:
        return None

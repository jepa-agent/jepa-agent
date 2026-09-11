"""Training: the world-model trainer, the training losses, and evaluation
utilities (run logging lives in :mod:`jepa_agent.logging`).

``jepa_agent.training.losses`` holds the training objectives (prediction
loss, target strategies, regularizers) — models compose them and test-time
adaptation shares them, so the trainer itself (which pulls the accelerate
stack) is imported lazily: importing the losses never pays for it.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jepa_agent.training.trainer import Trainer, seed_everything

__all__ = ["Trainer", "seed_everything"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from jepa_agent.training import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

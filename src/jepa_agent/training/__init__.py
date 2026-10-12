"""Training: the world-model trainer (``train_jepa_wm``), the TD-MPC2 trainer
(``train_tdmpc2``), the decoder probe (``train_decoder``), and the evaluation
utilities. Run logging and the metric accumulator live in
:mod:`jepa_agent.logging`, seeding in :mod:`jepa_agent.helpers`.

The training objective itself lives with the model
(:mod:`jepa_agent.models.objectives`), so the trainer — which pulls the
accelerate stack — is imported lazily: importing the package never pays for it.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jepa_agent.training.train_jepa_wm import Trainer

__all__ = ["Trainer"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from jepa_agent.training import train_jepa_wm

        return getattr(train_jepa_wm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Run logging: the wandb seam shared by training, planning, and the session.

:class:`RunLogger` is the slice of a ``wandb.Run`` this code uses (``log``,
``define_metric``), a protocol because the real implementer is wandb's own
class. :class:`NullRun` is "no logging", spelled out: what :func:`init_wandb`
returns when ``wandb.mode`` is ``disabled`` (the default), without importing
wandb, so tests and CI never touch the network. Entity and project come from
the config's ``wandb.*`` keys only — never hardcoded.
:class:`MetricAccumulator` is what the trainers feed a run: per-key running
means over an epoch.
"""

import logging  # the standard library; this module is only ever ``jepa_agent.logging``
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch

log = logging.getLogger(__name__)


@runtime_checkable
class RunLogger(Protocol):
    """The slice of a wandb run object this code uses; satisfied by ``wandb.Run``."""

    def log(self, data: dict[str, Any], /) -> None: ...

    def define_metric(self, name: str, /, *, step_metric: str) -> Any: ...


class NullRun:
    """No logging, spelled out: the run object when wandb is disabled."""

    def log(self, data: dict[str, Any], /) -> None:
        pass

    def define_metric(self, name: str, /, *, step_metric: str) -> None:
        pass


class MetricAccumulator:
    """Running (count, total) per key; ``flush`` returns the means and resets."""

    def __init__(self) -> None:
        self._stats: OrderedDict[str, tuple[int, float]] = OrderedDict()

    def update(self, logs: Mapping[str, Sequence[float] | torch.Tensor]) -> None:
        for key, value in logs.items():
            values = [value.detach().cpu().item()] if isinstance(value, torch.Tensor) else value
            count, total = self._stats.get(key, (0, 0.0))
            self._stats[key] = (count + len(values), total + float(sum(values)))

    def means(self) -> dict[str, float]:
        """Current means without resetting (for mid-epoch logging)."""
        return {key: total / count for key, (count, total) in self._stats.items()}

    def flush(self) -> dict[str, float]:
        means = self.means()
        self._stats = OrderedDict()
        return means


def init_wandb(
    cfg: Any,
    *,
    name: str | None = None,
    run_id: str | None = None,
    config: dict[str, Any] | None = None,
) -> RunLogger:
    """Start a wandb run from the config's ``wandb.*`` keys, or return a
    :class:`NullRun` when ``wandb.mode`` is ``disabled`` (the default)."""
    wandb_cfg = cfg.get("wandb", None) or {}
    mode = wandb_cfg.get("mode", "disabled")
    if mode in (None, "disabled"):
        return NullRun()

    import wandb

    run = wandb.init(
        entity=wandb_cfg.get("entity"),
        project=wandb_cfg.get("project"),
        mode=mode,
        name=name,
        id=run_id,
        resume="allow",
        config=config,
    )
    log.info("wandb run: %s (mode=%s)", run.id, mode)
    return run

"""Metric accumulation across an epoch and config-driven wandb setup."""

import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from jepa_agent.planning.base import NullRun, RunLogger

log = logging.getLogger(__name__)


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
    """Start a wandb run from the config's ``wandb.*`` keys.

    ``wandb.mode: disabled`` (the default) returns a no-op logger without even
    importing wandb, so tests and CI never touch the network. Entity/project
    come from config only — never hardcoded.
    """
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

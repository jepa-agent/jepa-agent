"""Planner base class and the logging seams shared by all planners."""

import json
from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.planning.objectives import ObjectiveFn


@runtime_checkable
class RunLogger(Protocol):
    """The slice of a wandb run object planners use; satisfied by ``wandb.Run``."""

    def log(self, data: dict[str, Any], /) -> None: ...


class NullRun:
    """No-op stand-in when wandb logging is disabled."""

    def log(self, data: dict[str, Any], **kwargs: Any) -> None:
        pass


class BasePlanner(ABC):
    """Freezes the world model and holds the pieces every planner needs.

    Args:
        log_filename: JSON-lines file for per-step logs; None disables dumping.
    """

    def __init__(
        self,
        wm: Any,  # structurally a WorldModel (rollout/encode_obs/...); dummies allowed in tests
        action_dim: int,
        objective_fn: ObjectiveFn,
        preprocessor: Preprocessor,
        evaluator: Any,
        wandb_run: RunLogger | None,
        log_filename: str | None,
    ) -> None:
        self.wm = wm
        self.wm.eval()
        for param in self.wm.parameters():
            param.requires_grad = False
        self.action_dim = action_dim
        self.objective_fn = objective_fn
        self.preprocessor = preprocessor
        self.device = next(wm.parameters()).device

        self.evaluator = evaluator
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        self.log_filename = log_filename  # do not log if None

    @property
    def horizon_fs_actions(self) -> int | None:
        """Planning horizon counted in frameskip actions — the unit-tagged
        name :class:`~jepa_agent.agents.planner.PlannerLike` requires. Alias
        of ``horizon`` (already at the frameskip stride: the session divides
        the env-step config value by ``frameskip`` before construction) until
        the agent migration renames the attribute itself."""
        return getattr(self, "horizon", None)

    def dump_logs(self, logs: dict[str, Any]) -> None:
        logs_entry = {
            key: (value.item() if isinstance(value, np.float32 | np.int32 | np.int64) else value)
            for key, value in logs.items()
        }
        if self.log_filename is not None:
            with open(self.log_filename, "a") as file:
                file.write(json.dumps(logs_entry) + "\n")

    @abstractmethod
    def plan(
        self,
        obs_0: dict[str, np.ndarray],
        obs_g: dict[str, np.ndarray],
        actions: torch.Tensor | None = None,
        step: int | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Plan actions from ``obs_0`` toward ``obs_g``.

        ``step`` is the 0-based replan index (staged objectives dispatch on it);
        open-loop planners may ignore it.

        Returns (actions (B, T, action_dim), action_len (B,) — steps until success,
        ``np.inf`` where undetermined).
        """

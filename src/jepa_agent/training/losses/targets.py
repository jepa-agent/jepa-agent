"""Target strategies: how prediction targets are built from online latents.

The strategy owns the collapse-relevant decision of whether (and how) gradients
flow into the target branch. Swapped via ``model/target`` configs. An EMA/momentum
target encoder plugs in here later: it can be an ``nn.Module`` (registered on the
world model so its weights checkpoint), re-encode ``obs``/``act`` with its own
encoder inside :meth:`build_targets`, and update itself in :meth:`post_optim_step`,
which the trainer calls after every optimizer step.
"""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from jepa_agent.models.jepa_wm import JEPAWorldModel


@runtime_checkable
class TargetStrategy(Protocol):
    def build_targets(
        self,
        model: "JEPAWorldModel",
        obs: dict[str, torch.Tensor],
        act: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Return z_tgt of shape (b, num_hist, p, d).

        ``z`` holds the online latents for all num_hist + num_pred frames; ``obs``
        and ``act`` are the raw inputs for strategies that re-encode.
        """
        ...

    def post_optim_step(self, model: "JEPAWorldModel") -> None:
        """Hook called by the trainer after each optimizer step (no-op unless EMA)."""
        ...


class StopGradTarget:
    """Targets are the last ``num_hist`` online latents, detached (``stop_grad=True``)."""

    def build_targets(
        self,
        model: "JEPAWorldModel",
        obs: dict[str, torch.Tensor],
        act: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        return z[:, model.num_pred :, :, :].detach()

    def post_optim_step(self, model: "JEPAWorldModel") -> None:
        pass


class OnlineTarget:
    """Targets share the online graph; gradients flow into the target branch
    (``stop_grad=False``, the collapse-prone regime)."""

    def build_targets(
        self,
        model: "JEPAWorldModel",
        obs: dict[str, torch.Tensor],
        act: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        return z[:, model.num_pred :, :, :]

    def post_optim_step(self, model: "JEPAWorldModel") -> None:
        pass

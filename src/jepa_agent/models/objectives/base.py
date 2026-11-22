"""Objective contracts: the loss context, the ``Loss`` term, and the weighted sum.

The world model's ``forward`` produces tensors and packs them into a
:class:`LossContext`; :class:`Objective` runs every configured :class:`Loss`
term on it and sums ``weight * value``. Terms are ``nn.Module``s (so a term
that owns parameters, e.g. an EMA encoder, checkpoints with the objective),
name the head they score when they need one, and decide their own
stop-gradient behavior. Nothing here knows about encoders, predictors, or
layouts beyond the tensors and views it is handed.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import ClassVar

import torch
from torch import nn

from jepa_agent.models.base import Modality


class TargetMode(StrEnum):
    """Where the prediction target comes from and whether gradient flows through it."""

    SG = "stop-grad"  # the online latents, detached: the default anti-collapse
    ONLINE = "online"  # the online latents with gradient: the collapse-prone regime
    EMA = "ema"  # an exponential-moving-average encoder's latents (not implemented yet)


class LatentSource(StrEnum):
    """Which latent a term scores."""

    Z = "z"  # the encoder latents of every frame
    Z_PRED = "z_pred"  # the predictor's one-step predictions


@dataclass(eq=False)
class LossContext:
    """Everything ``forward`` produced for one batch.

    Per-modality views are computed once, on first use, through ``split``, so
    terms read ``z_split[Modality.VISUAL]`` without the model spelling every
    view out.
    """

    obs: Mapping[str, torch.Tensor]
    act: torch.Tensor
    z: torch.Tensor  # (b, T, p, d) encoder latents for the whole window
    z_pred: torch.Tensor  # (b, num_hist, p, d) predictions num_pred frames ahead of the history
    z_tgt: torch.Tensor  # (b, num_hist, p, d) the frames they target (z[:, num_pred:]), attached
    heads: Mapping[str, nn.Module]  # the model's heads by name; each is a Head
    split: Callable[[torch.Tensor], dict[Modality, torch.Tensor]]  # encoder.split

    optimizer_step: int = 0  # completed optimizer steps; seeds variance-floor slices

    @cached_property
    def z_split(self) -> dict[Modality, torch.Tensor]:
        return self.split(self.z)

    @cached_property
    def z_pred_split(self) -> dict[Modality, torch.Tensor]:
        return self.split(self.z_pred)

    @cached_property
    def z_tgt_split(self) -> dict[Modality, torch.Tensor]:
        return self.split(self.z_tgt)


class Loss(nn.Module, ABC):
    """One scalar term of the objective.

    A term scores a ``source`` latent, possibly through a ``head``, against a
    target. Its gradient knob names the side it cuts: ``target`` for the target
    side, ``detach`` for the source. Every term uses the fields declared below
    for these concepts and never introduces another name for the same thing;
    a term's constructor exposes only the fields it can honor, the rest keep
    their default (docs/design/objectives.md). A term may also have
    hyperparameters of its own, beyond the shared fields and ``weight``: it
    declares their names in ``params`` and takes them as plain keyword
    arguments, and a declared name never renames a shared field. The world
    model fails at construction if a named head does not exist.

    Attributes:
        weight: multiplier in the total; 0 logs the term without training on it.
        enabled: runtime switch the trainer may flip (e.g. a decoder that starts
            training at a later epoch); a disabled term is neither computed
            nor logged.
    """

    params: ClassVar[tuple[str, ...]] = ()  # the term's own hyperparameters, declared by name
    head: str | None = None  # the head this term scores; None = scores the latent directly
    source: LatentSource = LatentSource.Z  # the latent scored: z | z_pred
    modality: Modality | None = None  # the observation stream scored; None = the fused latent
    target: TargetMode | None = None  # how the target side is built and whether it is cut
    detach: bool = False  # cut the source from the graph: the term then trains only its head

    def __init__(self, *, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = float(weight)
        self.enabled = True

    @abstractmethod
    def forward(self, ctx: LossContext) -> torch.Tensor:
        """The unweighted scalar value of this term."""


class Objective(nn.Module):
    """``loss = sum(term.weight * term(ctx))`` over the enabled terms."""

    def __init__(self, *, losses: Mapping[str, Loss]) -> None:
        super().__init__()
        self.losses = nn.ModuleDict(dict(losses))

    def terms(self) -> Iterator[tuple[str, Loss]]:
        """``(name, term)`` pairs, typed (``nn.ModuleDict`` values are bare modules)."""
        for name, module in self.losses.items():
            assert isinstance(module, Loss)
            yield name, module

    def term(self, name: str) -> Loss:
        module = self.losses[name]
        assert isinstance(module, Loss)
        return module

    @property
    def required_heads(self) -> set[str]:
        return {term.head for _, term in self.terms() if term.head is not None}

    def forward(self, ctx: LossContext) -> dict[str, torch.Tensor]:
        logs: dict[str, torch.Tensor] = {}
        total = ctx.z.new_zeros(())
        for name, term in self.terms():
            if not term.enabled:
                continue
            value = term(ctx)
            logs[name] = value
            total = total + term.weight * value
        logs["loss"] = total
        return logs

"""Component contracts for the world model.

Every submodule of :class:`~jepa_agent.models.jepa_wm.JEPAWorldModel` satisfies
one of three minimal abstract classes:

- :class:`Encoder` — anything to per-frame tokens ``(b, t, num_tokens, emb_dim)``.
  One contract serves visual backbones, vector (action/proprio) encoders, and
  the fused observation encoder; ``split`` returns the per-modality views of a
  latent the encoder produced.
- :class:`Predictor` — one causal step of latent dynamics, conditioned on
  action embeddings. It owns the history/prediction window and how actions
  are fused into the tokens.
- :class:`Head` — a named readout over a latent's modality views (a pixel
  decoder, a pooled global feature, an inverse-dynamics head, ...). Heads are
  optional, checkpointed with the model, and callable at inference through
  ``JEPAWorldModel.head``.

Enums replace booleans and string modes so a new choice is an additive value.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import torch
from torch import nn


def freeze(module: nn.Module) -> None:
    """Turn off ``requires_grad`` on every parameter: optimizers and DDP then never see them."""
    for param in module.parameters():
        param.requires_grad = False


class Modality(StrEnum):
    """Keys of observation and latent dicts. ``StrEnum`` members hash and
    compare equal to their string values, so ``obs[Modality.VISUAL]`` reads the
    plain ``"visual"``-keyed dicts envs and datasets produce."""

    VISUAL = "visual"
    PROPRIO = "proprio"
    ACTION = "action"


class Fusion(StrEnum):
    """How a single-token embedding (proprio, action) joins a token latent.

    ``BROADCAST`` copies the vector onto every token and concatenates on the
    embedding axis (tokens widen, the count is unchanged; legacy
    ``concat_dim=1``). ``TOKEN`` appends the vector as one extra token per
    frame (width unchanged, count + 1; legacy ``concat_dim=0``).
    """

    BROADCAST = "broadcast"
    TOKEN = "token"


class Encoder(nn.Module, ABC):
    """Input -> per-frame tokens.

    Attributes:
        emb_dim: width of each output token.
        num_tokens: tokens per frame (1 for vectors and global codes).
        modalities: the streams :meth:`split` returns, in the order they sit
            in ``z``; one entry for a single-stream encoder.
    """

    emb_dim: int
    num_tokens: int
    modalities: tuple[Modality, ...] = (Modality.VISUAL,)

    @abstractmethod
    def forward(self, x: Any) -> torch.Tensor:
        """``(b, t, ...)`` tensor, or an obs dict -> ``(b, t, num_tokens, emb_dim)``."""

    def split(self, z: torch.Tensor) -> dict[Modality, torch.Tensor]:
        """Per-modality views of a latent this encoder produced.

        Single-stream encoders return the whole latent under their modality;
        fused encoders override to undo their fusion.
        """
        if len(self.modalities) != 1:
            raise NotImplementedError(
                f"{type(self).__name__} fuses {self.modalities}; override split to undo it"
            )
        return {self.modalities[0]: z}


class Predictor(nn.Module, ABC):
    """One causal step of latent dynamics.

    Attributes:
        num_hist: history frames the predictor conditions on.
        num_pred: how many frames ahead each output predicts (DINO-WM's horizon):
            a training window holds ``num_hist + num_pred`` frames and the output
            for frame ``t`` is scored against frame ``t + num_pred``. Every shipped
            recipe uses 1, and ``JEPAWorldModel.rollout`` requires 1.
    """

    num_hist: int
    num_pred: int

    @abstractmethod
    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """``z (b, t, p, d)`` latents and ``a (b, t, p_a, d_a)`` action embeddings,
        aligned per frame -> ``(b, t, p, d)`` latents ``num_pred`` frames ahead
        (causal: output ``t`` depends on inputs ``<= t``)."""


class Head(nn.Module, ABC):
    """A named readout over a latent's modality views.

    Heads receive ``encoder.split(z)`` and return one tensor. ``trainable``
    only says whether the head's own parameters train. Whether a loss through
    the head also trains the encoder and predictor is the ``detach`` flag of
    the loss term that scores it. The two are independent: the default
    reconstruction trains the decoder on detached latents, and a frozen head
    with an attached term trains the representation through it.
    """

    def __init__(self, *, trainable: bool = True) -> None:
        super().__init__()
        self.trainable = trainable

    @abstractmethod
    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor: ...


class Decoder(Head):
    """Pixel readout: ``forward`` returns ``(b, t, 3, H, W)`` frames."""

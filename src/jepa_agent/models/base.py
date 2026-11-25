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
  ``WorldModel.head``.
- :class:`WorldModel` — the composition every model family shares: an
  ``encoder``, an ``action_encoder``, a ``predictor``, and named ``heads``, with
  ``encode`` / ``predict`` / ``rollout`` / ``head`` / ``decode`` implemented
  once. Planners, evaluators, and probes use nothing else.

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


#: The observation key of frozen features: the output of the visual encoder's frozen part
#: (a DINOv2 backbone's tokens), cached by :mod:`jepa_agent.data.feature_cache` and read in
#: place of encoding ``visual`` frames. An observation key, not a :class:`Modality`: the
#: encoder turns it into the visual part of ``z``.
FROZEN_FEATURES = "frozen_features"


class Fusion(StrEnum):
    """How token latents are concatenated: a single-token embedding (proprio, action)
    joining a token latent, or the parts of a
    :class:`~jepa_agent.models.encoders.ConcatEncoder`.

    ``BROADCAST`` concatenates on the embedding axis (tokens widen, the count is
    unchanged; legacy ``concat_dim=1``); a single-token embedding is first copied onto
    every token. ``TOKEN`` concatenates on the token axis (width unchanged, the counts
    add up; a single-token embedding becomes one extra token per frame; legacy
    ``concat_dim=0``).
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
    """Pixel readout: ``forward`` returns ``(b, t, c, H, W)`` frames, 3 channels per RGB
    view it decodes (one view, or several stacked on the channel axis)."""

    @abstractmethod
    def check_tokens(self, num_tokens: int) -> None:
        """Raise ``ValueError`` unless this decoder reads a visual latent of ``num_tokens``
        tokens per frame. The model factory calls it with the visual encoder's count, so
        a layout the decoder cannot read fails at build time, not at the first step."""


class WorldModel(nn.Module):
    """A world model: an observation encoder, an action tokenizer, a predictor,
    and named heads — and the consumer surface planners, evaluators, and probes
    use of any model family.

    ``encode`` maps observations to per-frame token latents, ``predict`` steps
    them under raw actions through the predictor, ``rollout`` chains predictions
    from seed frames, and ``head`` / ``decode`` read a latent out. Per-modality
    token views come from ``encoder.split(z)``, and ``heads`` hold :class:`Head`s
    only: a family's other readouts (TD-MPC2's value heads) are its own
    attributes (docs/design/world-model.md, "Two consumer contracts"). Training
    is the family's business:
    :class:`~jepa_agent.models.jepa_wm.JEPAWorldModel` scores a weighted
    objective in ``forward``; TD-MPC2 updates in its trainer.

    Attributes:
        encoder: the observation encoder; ``split`` gives per-modality token views.
        action_encoder: raw actions ``(b, t, action_dim)`` -> action tokens.
        predictor: one causal step of latent dynamics over the tokens.
        heads: named :class:`Head`s over the latent, any subset (``decoder``, ...).
        num_hist: seed frames the predictor conditions on (``rollout`` needs them).
        num_pred: how far ahead each prediction lands; ``rollout`` requires 1.
    """

    encoder: Encoder
    action_encoder: Encoder
    predictor: Predictor
    heads: nn.ModuleDict
    num_hist: int
    num_pred: int

    def __init__(self, heads: Mapping[str, Head] | None = None) -> None:
        """Register the named heads; a head with ``trainable`` off is frozen
        here, so the flag means the same for every family."""
        super().__init__()
        self.heads = nn.ModuleDict(dict(heads or {}))
        for head in self.heads.values():
            if not head.trainable:
                freeze(head)

    def encode(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """obs dict of ``(b, t, ...)`` -> latents ``(b, t, p, d)``."""
        return self.encoder(obs)

    def predict(
        self, z: torch.Tensor, act: torch.Tensor, predictor: nn.Module | None = None
    ) -> torch.Tensor:
        """``(b, t, p, d)`` latents + ``(b, t, action_dim)`` raw actions taken at
        those frames -> ``(b, t, p, d)`` latents ``num_pred`` frames ahead (causal).

        ``predictor`` overrides the model's own for this call and nothing else.
        A caller that has wrapped the predictor -- ``torch.compile`` is the one
        that matters -- passes its wrapper here instead of assigning it onto the
        model, so a world model shared with another caller is not altered
        underneath it.
        """
        # Compiled predictor wrappers cannot be tested for truthiness.
        return (self.predictor if predictor is None else predictor)(z, self.action_encoder(act))

    def _require_single_step_prediction(self) -> None:
        if self.num_pred != 1:
            raise NotImplementedError(
                f"rollout appends each prediction as the next frame; num_pred={self.num_pred} "
                "predicts further ahead"
            )

    def rollout(
        self,
        obs_0: Mapping[str, torch.Tensor],
        act: torch.Tensor,
        predictor: nn.Module | None = None,
    ) -> torch.Tensor:
        """Autoregressive latent rollout.

        obs_0: ``(b, n, ...)`` seed frames; act: ``(b, n + T, action_dim)``, the
        first ``n`` paired with the seed frames. Returns ``(b, n + T + 1, p, d)``:
        the seed latents followed by one predicted frame per action. Each
        prediction is appended as the next frame, so the predictor's horizon
        must be one.
        """
        # Guard BEFORE encoding: an unsupported config used to fail without
        # touching the observations, and should keep doing so.
        self._require_single_step_prediction()
        return self.rollout_from_z(self.encode(obs_0), act, predictor=predictor)

    def rollout_from_z(
        self,
        z: torch.Tensor,
        act: torch.Tensor,
        predictor: nn.Module | None = None,
    ) -> torch.Tensor:
        """``rollout`` starting from latents that are already encoded.

        z: ``(b, n, p, d)`` seed latents; act: ``(b, n + T, action_dim)``. Same
        contract and same result as ``rollout``, which is a thin wrapper around
        this.

        Planners call this directly. A planner scores many action sequences
        against ONE starting frame, so encoding that frame once and repeating
        the latent replaces repeating the pixels and re-encoding them for every
        candidate. ``predictor`` is passed through to ``predict``.
        """
        self._require_single_step_prediction()
        num_init = z.shape[1]
        for k in range(num_init, act.shape[1] + 1):
            z_hist = z[:, -self.num_hist :]
            a_hist = act[:, :k][:, -z_hist.shape[1] :]
            z_next = self.predict(z_hist, a_hist, predictor=predictor)[:, -1:]
            z = torch.cat([z, z_next], dim=1)
        return z

    def head(self, name: str, z: torch.Tensor) -> torch.Tensor:
        """Apply the named head to a latent."""
        if name not in self.heads:
            raise KeyError(f"model has no head {name!r}; available: {sorted(self.heads)}")
        return self.heads[name](self.encoder.split(z))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``(b, t, p, d)`` latents -> ``(b, t, c, H, W)`` frames through the ``decoder``
        head, 3 channels per camera view."""
        return self.head("decoder", z)

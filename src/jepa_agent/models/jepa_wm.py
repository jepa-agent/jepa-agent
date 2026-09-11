"""The JEPA world model: encoder + action encoder + predictor, optional heads,
and the training objective.

``forward`` is the training step: encode, predict one step over the history,
and hand every tensor to the objective, which is a weighted sum of loss terms
(:mod:`jepa_agent.models.objectives`). Inference consumers use ``encode``,
``predict``, ``rollout``, and ``head``; per-modality views of any latent come
from ``encoder.split``.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from jepa_agent.models.base import Encoder, Head, Modality, Predictor
from jepa_agent.models.objectives.base import LossContext, Objective

log = logging.getLogger(__name__)

_CORE = ("encoder", "action_encoder", "predictor", "objective")


@dataclass
class JEPAWorldModelOutput:
    loss: torch.Tensor  # the objective's weighted total
    logs: dict[str, torch.Tensor]  # every loss term by name plus "loss"
    z: torch.Tensor  # (b, num_hist + num_pred, p, d) encoder latents of the whole window
    z_pred: torch.Tensor  # (b, num_hist, p, d) one-step predictions from the history


def _freeze(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


class JEPAWorldModel(nn.Module):
    """Composition of the core components, named heads, and the objective.

    Submodule attribute names (``encoder``, ``action_encoder``, ``predictor``,
    ``heads``, ``objective``) are a stable contract: checkpoint components map
    onto them, and test-time adaptation reaches parameters through them.

    ``train_encoder`` governs the visual encoder; the proprio tokenizer inside
    the observation encoder trains with the action tokenizer under
    ``train_action_encoder``, as it always has. Heads carry their own
    ``trainable`` flag. A flag that is off freezes the parameters, so DDP and
    the optimizers never see them.
    """

    def __init__(
        self,
        *,
        encoder: Encoder,
        action_encoder: Encoder,
        predictor: Predictor,
        objective: Objective,
        heads: Mapping[str, Head] | None = None,
        train_encoder: bool = True,
        train_action_encoder: bool = True,
        train_predictor: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        heads_typed: dict[str, Head] = dict(heads or {})
        self.heads = nn.ModuleDict(heads_typed)
        self.objective = objective
        self.train_encoder = train_encoder
        self.train_action_encoder = train_action_encoder
        self.train_predictor = train_predictor

        self.num_hist: int = predictor.num_hist
        self.num_pred: int = predictor.num_pred

        clashes = set(self.heads) & set(_CORE)
        if clashes:
            raise ValueError(f"head names clash with core components: {sorted(clashes)}")
        missing = {
            name: term.head
            for name, term in objective.terms()
            if term.head is not None and term.head not in self.heads
        }
        if missing:
            raise ValueError(
                f"objective terms read heads the model does not have: {missing}; "
                f"available heads: {sorted(self.heads)}"
            )
        unknown = {
            name: term.modality
            for name, term in objective.terms()
            if term.modality is not None and term.modality not in encoder.modalities
        }
        if unknown:
            raise ValueError(
                f"objective terms read modalities the encoder does not produce: {unknown}; "
                f"encoder produces {encoder.modalities}"
            )
        unused = {
            name for name, head in heads_typed.items() if head.trainable
        } - objective.required_heads
        if unused:
            # Unscored trainable parameters never receive a gradient, and DDP's
            # reducer raises on them at the first backward.
            raise ValueError(
                f"trainable heads {sorted(unused)} are read by no loss term; set "
                "trainable: false to keep them for inference only, or add a term that "
                "reads them"
            )

        if not train_encoder:
            _freeze(getattr(encoder, "visual", encoder))
        if not train_action_encoder:
            _freeze(action_encoder)
            proprio = getattr(encoder, "proprio", None)
            if proprio is not None:
                _freeze(proprio)
        if not train_predictor:
            _freeze(predictor)
        for head in heads_typed.values():
            if not head.trainable:
                _freeze(head)

        log.info("encoder: %s", type(encoder).__name__)
        log.info(
            "predictor: %s (num_hist=%d, num_pred=%d)",
            type(predictor).__name__,
            self.num_hist,
            self.num_pred,
        )
        log.info("heads: %s", {n: type(h).__name__ for n, h in heads_typed.items()} or "none")
        log.info("objective: %s", {n: type(t).__name__ for n, t in objective.terms()})

    # -- inference surface ------------------------------------------------

    def encode(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """obs dict of (b, t, ...) -> z (b, t, p, d)."""
        return self.encoder(obs)

    def predict(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """(b, t, p, d) latents + (b, t, action_dim) raw actions taken at those
        frames -> (b, t, p, d) next-step latents (causal)."""
        return self.predictor(z, self.action_encoder(act))

    def rollout(self, obs_0: Mapping[str, torch.Tensor], act: torch.Tensor) -> torch.Tensor:
        """Autoregressive latent rollout.

        obs_0: (b, n, ...) seed frames; act: (b, n + T, action_dim), the first n
        paired with the seed frames. Returns (b, n + T + 1, p, d): the seed
        latents followed by one predicted frame per action.
        """
        z = self.encode(obs_0)
        num_init = z.shape[1]
        for k in range(num_init, act.shape[1] + 1):
            z_hist = z[:, -self.num_hist :]
            a_hist = act[:, :k][:, -z_hist.shape[1] :]
            z_next = self.predict(z_hist, a_hist)[:, -1:]
            z = torch.cat([z, z_next], dim=1)
        return z

    def head(self, name: str, z: torch.Tensor) -> torch.Tensor:
        """Apply the named head to a latent."""
        if name not in self.heads:
            raise KeyError(f"model has no head {name!r}; available: {sorted(self.heads)}")
        return self.heads[name](self.encoder.split(z))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(b, t, p, d) -> (b, t, 3, H, W) through the ``decoder`` head."""
        return self.head("decoder", z)

    # -- training step ----------------------------------------------------

    def forward(self, obs: Mapping[str, torch.Tensor], act: torch.Tensor) -> JEPAWorldModelOutput:
        """obs: (b, num_hist + num_pred, ...) frames; act aligned per frame."""
        z = self.encode(obs)
        z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])
        ctx = LossContext(
            obs=obs,
            act=act,
            z=z,
            z_pred=z_pred,
            z_tgt=z[:, self.num_pred :],
            heads=dict(self.heads.items()),
            split=self.encoder.split,
        )
        logs = self.objective(ctx)
        return JEPAWorldModelOutput(loss=logs["loss"], logs=logs, z=z, z_pred=z_pred)


__all__ = ["JEPAWorldModel", "JEPAWorldModelOutput", "Modality"]

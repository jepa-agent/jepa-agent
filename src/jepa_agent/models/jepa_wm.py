"""The JEPA world model: encoder + action encoder + predictor, optional heads,
and the training objective.

``forward`` is the training step: encode, predict one step over the history,
and hand every tensor to the objective, which is a weighted sum of loss terms
(:mod:`jepa_agent.models.objectives`). Inference consumers use ``encode``,
``predict``, ``rollout``, and ``head``; per-modality views of any latent come
from ``encoder.split``.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from jepa_agent.models.base import Encoder, Head, Modality, Predictor, freeze
from jepa_agent.models.objectives.base import LossContext, Objective

_CORE = ("encoder", "action_encoder", "predictor", "objective")


@dataclass
class JEPAWorldModelOutput:
    loss: torch.Tensor  # the objective's weighted total
    logs: dict[str, torch.Tensor]  # every loss term by name plus "loss"
    z: torch.Tensor  # (b, num_hist + num_pred, p, d) encoder latents of the whole window
    z_pred: torch.Tensor  # (b, num_hist, p, d) predictions num_pred frames ahead of the history


def _check_wiring(encoder: Encoder, heads: Mapping[str, Head], objective: Objective) -> None:
    """Fail at construction for what DDP or the first forward would fail on later."""
    terms = list(objective.terms())
    clashes = set(heads) & set(_CORE)
    missing = {n: t.head for n, t in terms if t.head is not None and t.head not in heads}
    unknown = {n: t.modality for n, t in terms if t.modality not in (None, *encoder.modalities)}
    unscored = {n for n, h in heads.items() if h.trainable} - objective.required_heads
    if clashes:
        raise ValueError(f"head names clash with core components: {sorted(clashes)}")
    if missing:
        raise ValueError(
            f"objective terms read heads the model does not have: {missing}; "
            f"available heads: {sorted(heads)}"
        )
    if unknown:
        raise ValueError(
            f"objective terms read modalities the encoder does not produce: {unknown}; "
            f"encoder produces {encoder.modalities}"
        )
    if unscored:  # never receive a gradient; DDP's reducer raises on them at the first backward
        raise ValueError(
            f"trainable heads {sorted(unscored)} are read by no loss term; set "
            "trainable: false to keep them for inference only, or add a term that reads them"
        )


class JEPAWorldModel(nn.Module):
    """Composition of the core components, named heads, and the objective.

    Submodule attribute names (``encoder``, ``action_encoder``, ``predictor``,
    ``heads``, ``objective``) are a stable contract: checkpoint components map
    onto them, and test-time adaptation reaches parameters through them.

    Which parameters train is decided before composition: ``requires_grad`` is
    the single source of truth, set by :func:`~jepa_agent.models.build.build_jepa_wm`
    from the ``train_*`` config flags (it knows the encoder's layout) and here
    for heads whose ``trainable`` flag is off.
    """

    def __init__(
        self,
        *,
        encoder: Encoder,
        action_encoder: Encoder,
        predictor: Predictor,
        objective: Objective,
        heads: Mapping[str, Head] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.objective = objective
        self.heads = nn.ModuleDict(dict(heads or {}))
        self.num_hist: int = predictor.num_hist  # plain ints, readable through a DDP wrapper
        self.num_pred: int = predictor.num_pred
        _check_wiring(encoder, dict(heads or {}), objective)
        for head in (heads or {}).values():
            if not head.trainable:
                freeze(head)

    # -- inference surface ------------------------------------------------

    def encode(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """obs dict of (b, t, ...) -> z (b, t, p, d)."""
        return self.encoder(obs)

    def predict(
        self, z: torch.Tensor, act: torch.Tensor, predictor: torch.nn.Module | None = None
    ) -> torch.Tensor:
        """(b, t, p, d) latents + (b, t, action_dim) raw actions taken at those
        frames -> (b, t, p, d) latents ``num_pred`` frames ahead (causal).

        ``predictor`` overrides the model's own for this call and nothing else.
        A caller that has wrapped the predictor -- ``torch.compile`` is the one
        that matters -- passes its wrapper here instead of assigning it onto the
        model, so a world model shared with another caller is not altered
        underneath it.
        """
        return (predictor or self.predictor)(z, self.action_encoder(act))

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
        predictor: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        """Autoregressive latent rollout.

        obs_0: (b, n, ...) seed frames; act: (b, n + T, action_dim), the first n
        paired with the seed frames. Returns (b, n + T + 1, p, d): the seed
        latents followed by one predicted frame per action. Each prediction is
        appended as the next frame, so the predictor's horizon must be one.
        """
        # Guard BEFORE encoding: an unsupported config used to fail without
        # touching the observations, and should keep doing so.
        self._require_single_step_prediction()
        return self.rollout_from_z(self.encode(obs_0), act, predictor=predictor)

    def rollout_from_z(
        self,
        z: torch.Tensor,
        act: torch.Tensor,
        predictor: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        """``rollout`` starting from latents that are already encoded.

        z: (b, n, p, d) seed latents; act: (b, n + T, action_dim). Same contract
        and same result as ``rollout``, which is now a thin wrapper around this.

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
        """(b, t, p, d) -> (b, t, 3, H, W) through the ``decoder`` head."""
        return self.head("decoder", z)

    # -- training step ----------------------------------------------------

    def forward(self, obs: Mapping[str, torch.Tensor], act: torch.Tensor) -> JEPAWorldModelOutput:
        """obs: (b, num_hist + num_pred, ...) frames; act aligned per frame.

        The prediction for history frame ``t`` is scored against frame
        ``t + num_pred`` (DINO-WM's horizon; 1 in every shipped recipe).
        """
        z = self.encode(obs)
        z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])
        ctx = LossContext(
            obs=obs,
            act=act,
            z=z,
            z_pred=z_pred,
            z_tgt=z[:, self.num_pred :],  # frame t + num_pred for history frame t
            heads=dict(self.heads.items()),
            split=self.encoder.split,
        )
        logs = self.objective(ctx)
        return JEPAWorldModelOutput(loss=logs["loss"], logs=logs, z=z, z_pred=z_pred)


__all__ = ["JEPAWorldModel", "JEPAWorldModelOutput", "Modality"]

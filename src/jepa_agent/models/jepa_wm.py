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

from jepa_agent.models.base import Encoder, Head, Modality, Predictor, WorldModel
from jepa_agent.models.objectives.base import LossContext, Objective
from jepa_agent.models.objectives.vicreg import VarianceFloor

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
    for _, term in terms:
        if (
            isinstance(term, VarianceFloor)
            and term.config.slow_blocks
            and (Modality.PROPRIO in encoder.modalities or encoder.num_tokens != 1)
        ):
            raise ValueError(
                "slow channels need a single-token visual latent without fused proprio; "
                "select a single-token encoder and model/proprio_encoder=none"
            )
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


class JEPAWorldModel(WorldModel):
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
        super().__init__(heads)
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.objective = objective
        self.num_hist: int = predictor.num_hist  # plain ints, readable through a DDP wrapper
        self.num_pred: int = predictor.num_pred
        _check_wiring(encoder, dict(heads or {}), objective)

    # -- training step ----------------------------------------------------

    def forward(
        self, obs: Mapping[str, torch.Tensor], act: torch.Tensor, *, optimizer_step: int = 0
    ) -> JEPAWorldModelOutput:
        """obs: (b, num_hist + num_pred, ...) frames; act aligned per frame.

        The prediction for history frame ``t`` is scored against frame
        ``t + num_pred`` (DINO-WM's horizon; 1 in every shipped recipe).
        """
        z = self.encode(obs)
        z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])
        ctx = LossContext(
            optimizer_step=optimizer_step,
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

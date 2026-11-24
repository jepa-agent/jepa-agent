"""World-model factory: config + data dims -> a ready :class:`JEPAWorldModel`.

Shared by training, planning, and checkpoint loading so derived quantities
(predictor token count and width, tokenizer channels, decoder width) have a
single home. The factory takes only ``(cfg, action_dim, proprio_dim)`` — never
a dataset object — so models can be rebuilt in any context.
"""

import inspect
import logging
from collections.abc import Mapping
from typing import Any

import hydra
from omegaconf import DictConfig

from jepa_agent.models.base import Decoder, Encoder, Fusion, Head, Modality, Predictor, freeze
from jepa_agent.models.encoders.concat import ConcatEncoder
from jepa_agent.models.encoders.pool import GridPool
from jepa_agent.models.heads.inverse_dynamics import InverseDynamicsHead
from jepa_agent.models.heads.transposed_conv import TransposedConvDecoder
from jepa_agent.models.heads.views import ViewsDecoder
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.models.objectives.base import Objective
from jepa_agent.models.objectives.inverse_dynamics import InverseDynamicsMSE

log = logging.getLogger(__name__)


def decoded_views(visual: Encoder) -> int:
    """How many camera views a pixel decoder reconstructs from ``visual``'s tokens: the
    parts of a ``TOKEN`` :class:`ConcatEncoder` over channel slices, else 1. The pixel
    decoders read one square token grid per RGB view; any other layout is refused,
    looking through a :class:`GridPool`, which keeps its encoder's views."""
    hint = "drop the decoder with model/head@model.heads.decoder=none model/objective=latent"
    inner = visual  # through the wrappers that keep their encoder's views
    while True:
        if isinstance(inner, GridPool):
            inner = inner.encoder
        elif isinstance(inner, ConcatEncoder) and len(inner.part_names) == 1:
            part = inner.part_encoder(inner.part_names[0])
            if not isinstance(part, ConcatEncoder | GridPool):
                break
            inner = part
        else:
            break
    views = 1
    if isinstance(inner, ConcatEncoder):
        if inner.channels is not None and set(inner.channels.values()) != {3}:
            raise ValueError(
                f"a pixel decoder reconstructs RGB views, got the channels {inner.channels}: {hint}"
            )
        if len(inner.part_names) > 1:
            if inner.channels is None or inner.fusion is not Fusion.TOKEN:
                raise ValueError(
                    f"a pixel decoder reads camera views whose tokens follow one another, but "
                    f"the visual encoder fuses {list(inner.part_names)} by "
                    f"{inner.fusion.value}: {hint}"
                )
            if len(set(inner.counts.values())) > 1:
                raise ValueError(
                    f"a pixel decoder reads views of one size, got the tokens {inner.counts}: "
                    f"{hint}"
                )
            views = len(inner.part_names)
    grid = visual.num_tokens // views
    side = round(grid**0.5)
    if side * side != grid:
        raise ValueError(f"a pixel decoder reads a square token grid per view, got {grid}: {hint}")
    return views


def build_head(
    head_cfg: Mapping[str, Any],
    *,
    emb_dim: int,
    encoder_cfg: Mapping[str, Any],
    action_dim: int | None = None,
    visual: Encoder | None = None,
) -> Head:
    """Size decoders and action readouts from the model dimensions.

    Heads accepting ``action_dim`` receive the predictor action block width
    and the visual latent width. Other heads use their configured dimensions.

    A decoder that can invert the encoder's projector (``projector_cfg`` in its
    signature, e.g. ``VQVAEDecoder``) receives the projector's conv layers; any
    other decoder is built from ``emb_dim`` alone. Given the ``visual`` encoder, a
    decoder over several camera views (:func:`decoded_views`) decodes each view.
    """
    kwargs: dict[str, Any] = {}
    cls = hydra.utils.get_class(head_cfg["_target_"])
    if "action_dim" in inspect.signature(cls).parameters:
        if action_dim is None:
            raise ValueError("an action readout head requires action_dim")
        kwargs.update(emb_dim=emb_dim, action_dim=action_dim)
    if issubclass(cls, Decoder):
        kwargs["emb_dim"] = emb_dim
        projector_cfg = encoder_cfg.get("projector")
        inverts_projector = "projector_cfg" in inspect.signature(cls.__init__).parameters
        if projector_cfg is not None and "conv_layers" in projector_cfg and inverts_projector:
            kwargs["projector_cfg"] = projector_cfg
            log.info("Passing projector_cfg to the decoder")
    head = hydra.utils.instantiate(head_cfg, _recursive_=False, **kwargs)
    if visual is None or not isinstance(head, Decoder):
        return head
    views = decoded_views(visual)
    if isinstance(head, TransposedConvDecoder) and visual.num_tokens != views:
        raise ValueError(
            f"{type(head).__name__} decodes one token per view, but the visual encoder emits "
            f"{visual.num_tokens // views}; a token grid takes model/head@model.heads.decoder=vqvae"
        )
    return ViewsDecoder(head, views) if views > 1 else head


def build_jepa_wm(cfg: DictConfig, *, action_dim: int, proprio_dim: int) -> JEPAWorldModel:
    """Instantiate every component from the ``model`` config group.

    Args:
        cfg: the resolved ``model`` node (encoder / proprio_encoder / action_encoder /
            predictor / heads / objective plus scalar dims and flags).
        action_dim: processed dataset action block width, including frameskip concatenation.
        proprio_dim: raw proprio dimensionality (ignored when the proprio
            encoder is disabled via ``model/proprio_encoder=none``).
    """
    visual: Encoder = hydra.utils.instantiate(cfg.encoder)

    proprio: Encoder | None = None
    if cfg.proprio_encoder is not None:
        proprio = hydra.utils.instantiate(
            cfg.proprio_encoder,
            in_chans=proprio_dim,
            emb_dim=cfg.proprio_emb_dim,
            modality=Modality.PROPRIO,
        )
    # The observation encoder concatenates the visual and proprio tokens per cfg.fusion.
    # Configs and checkpoints written before the repeat was removed carry
    # num_proprio_repeat, always 1.
    if int(cfg.get("num_proprio_repeat", 1)) != 1:
        raise ValueError(
            f"model.num_proprio_repeat={cfg.num_proprio_repeat}: the proprio embedding is "
            "no longer repeated; widen it with model.proprio_emb_dim instead"
        )
    encoders: dict[str, Encoder] = {Modality.VISUAL: visual}
    if proprio is not None:
        encoders[Modality.PROPRIO] = proprio
    encoder = ConcatEncoder(encoders, fusion=Fusion(cfg.fusion))

    action_encoder: Encoder = hydra.utils.instantiate(
        cfg.action_encoder,
        in_chans=action_dim,
        emb_dim=cfg.action_emb_dim,
        modality=Modality.ACTION,
    )

    predictor: Predictor = hydra.utils.instantiate(
        cfg.predictor,
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=action_encoder.emb_dim,
    )

    heads = {
        name: build_head(
            head_cfg,
            emb_dim=visual.emb_dim,
            encoder_cfg=cfg.encoder,
            action_dim=action_dim,
            visual=visual,
        )
        for name, head_cfg in (cfg.get("heads") or {}).items()
        if head_cfg and "_target_" in head_cfg  # model/head@...=none composes to an empty node
    }
    for term_cfg in (cfg.objective.get("losses") or {}).values():
        if (
            isinstance(term_cfg, Mapping)
            and "hidden_dim" in term_cfg
            and "_target_" in term_cfg
            and issubclass(hydra.utils.get_class(term_cfg["_target_"]), InverseDynamicsMSE)
        ):
            raise ValueError(
                "InverseDynamicsMSE.hidden_dim was removed; move hidden_dim to "
                f"model.heads.{term_cfg.get('head', 'inverse_dynamics')}.hidden_dim"
            )
    objective: Objective = hydra.utils.instantiate(cfg.objective, _convert_="all")

    for _, term in objective.terms():
        if isinstance(term, InverseDynamicsMSE):
            if predictor.num_pred != 1:
                raise ValueError("inverse dynamics requires predictor.num_pred=1")
            if term.head not in heads:
                raise ValueError(
                    f"inverse dynamics head {term.head!r} is missing; declare an "
                    f"InverseDynamicsHead under model.heads.{term.head} (the "
                    "+model/loss=inverse_dynamics recipe declares the default one)"
                )
            if not isinstance(heads[term.head], InverseDynamicsHead):
                raise ValueError(
                    f"inverse dynamics head {term.head!r} must be an InverseDynamicsHead; "
                    "+model/loss=inverse_dynamics declares the default head, or declare "
                    f"an InverseDynamicsHead under model.heads.{term.head}"
                )

    # The train_* flags become requires_grad here, where the encoder's layout is
    # known: train_encoder is the visual encoder; the proprio tokenizer trains
    # with the action tokenizer under train_action_encoder, as it always has.
    if not cfg.train_encoder:
        freeze(visual)
    if not cfg.train_action_encoder:
        freeze(action_encoder)
        if proprio is not None:
            freeze(proprio)
    if not cfg.train_predictor:
        freeze(predictor)

    log.info(
        "world model: encoder=%s predictor=%s(num_hist=%d, num_pred=%d) heads=%s objective=%s",
        type(visual).__name__,
        type(predictor).__name__,
        predictor.num_hist,
        predictor.num_pred,
        {n: type(h).__name__ for n, h in heads.items()} or "none",
        {n: type(t).__name__ for n, t in objective.terms()},
    )
    return JEPAWorldModel(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        heads=heads,
        objective=objective,
    )

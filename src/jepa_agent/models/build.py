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
from jepa_agent.models.encoders.concat import ConcatEncoder, token_grids
from jepa_agent.models.encoders.pool import GridPool
from jepa_agent.models.heads.inverse_dynamics import InverseDynamicsHead
from jepa_agent.models.heads.views import ViewsDecoder
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.models.objectives.base import Objective
from jepa_agent.models.objectives.inverse_dynamics import InverseDynamicsMSE

log = logging.getLogger(__name__)


_NO_DECODER = "decode another visual encoder, or train without a pixel decoder"


def decoded_views(visual: Encoder) -> int:
    """How many camera views a pixel decoder reconstructs from ``visual``'s tokens: one
    per square token grid (:func:`token_grids`). The grids must be of one size, and
    each must be read from one RGB view, 3 input channels, at every channel split of a
    :class:`ConcatEncoder` (looking through a :class:`GridPool`); any other layout is
    refused."""
    grids = token_grids(visual)
    if not grids:
        raise ValueError(
            f"a pixel decoder reads square token grids, but the visual encoder's "
            f"{visual.num_tokens} tokens are not: {_NO_DECODER}"
        )
    if len(set(grids)) > 1:
        raise ValueError(
            f"a pixel decoder reads views of one size, but the visual encoder's token grids "
            f"have {list(grids)} tokens: {_NO_DECODER}"
        )
    _check_rgb_views(visual, None)
    return len(grids)


def _check_rgb_views(encoder: Encoder, channels: int | None) -> None:
    """Refuse an encoder reading ``channels`` input channels (unknown above the first
    channel split) into anything but one token grid per RGB view, and the same for
    every encoder nested in it."""
    if isinstance(encoder, GridPool):
        _check_rgb_views(encoder.encoder, channels)
    elif isinstance(encoder, ConcatEncoder):
        for name in encoder.part_names:
            part_channels = None if encoder.channels is None else encoder.channels[name]
            _check_rgb_views(encoder.part_encoder(name), part_channels)
        if encoder.channels is not None:  # equal to the parent's slice (ConcatEncoder checks)
            channels = sum(encoder.channels.values())
    grids = len(token_grids(encoder))
    if channels is not None and channels != 3 * grids:
        what = (
            f"the ConcatEncoder over {list(encoder.part_names)} ({encoder.fusion.value})"
            if isinstance(encoder, ConcatEncoder)
            else type(encoder).__name__
        )
        raise ValueError(
            f"a pixel decoder reconstructs one RGB view (3 channels) per token grid, but "
            f"{what} reads {channels} channels into {grids} token grids: {_NO_DECODER}"
        )


def build_head(
    head_cfg: Mapping[str, Any],
    *,
    emb_dim: int,
    encoder_cfg: Mapping[str, Any],
    visual: Encoder,
    action_dim: int | None = None,
) -> Head:
    """Size decoders and action readouts from the model dimensions.

    Heads accepting ``action_dim`` receive the predictor action block width
    and the visual latent width. Other heads use their configured dimensions.

    A decoder that can invert the encoder's projector (``projector_cfg`` in its
    signature, e.g. ``VQVAEDecoder``) receives the projector's conv layers; any
    other decoder is built from ``emb_dim`` alone. A decoder reads the ``visual``
    encoder's tokens: over several camera views (:func:`decoded_views`) it decodes
    each view (:class:`ViewsDecoder`), and a layout it cannot read is refused here
    (:meth:`Decoder.check_tokens`).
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
    if not isinstance(head, Decoder):
        return head
    views = decoded_views(visual)
    if views > 1:
        head = ViewsDecoder(head, views)
    head.check_tokens(visual.num_tokens)
    return head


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
    if isinstance(visual, ConcatEncoder) and visual.channels is None:
        # a GridPool or a channel split refuses such an encoder inside it
        raise ValueError(
            f"model.encoder is a ConcatEncoder over the parts {list(visual.part_names)} of a "
            "dict, but it receives the frames, one tensor: give it channels"
        )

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

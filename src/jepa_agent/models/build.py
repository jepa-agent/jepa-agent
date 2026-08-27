"""World-model factory: config + data dims -> a ready :class:`JEPAWorldModel`.

Shared by training, planning, and checkpoint loading so derived quantities
(predictor token count and width, tokenizer channels) have a single home. The
factory takes only ``(cfg, action_dim, proprio_dim)`` — never a dataset object —
so models can be rebuilt in any context.
"""

import logging
from typing import Any, cast

import hydra
from omegaconf import DictConfig
from torch import nn

from jepa_agent.models.conditioning import ActionConditioner
from jepa_agent.models.jepa_wm import JEPAWorldModel

log = logging.getLogger(__name__)


def _freeze(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def _num_base_patches(encoder: Any, image_size: int) -> int:
    if encoder.latent_ndim == 1:
        return 1
    num_side_patches = image_size // 16  # decoder token-grid stride
    return num_side_patches**2


def build_jepa_wm(cfg: DictConfig, *, action_dim: int, proprio_dim: int) -> JEPAWorldModel:
    """Instantiate every component from the ``model`` config group.

    Args:
        cfg: the resolved ``model`` node (encoder/predictor/decoder/action-proprio encoders/
            conditioning/target/regularizers plus scalar dims).
        action_dim: raw action dimensionality from the dataset/env.
        proprio_dim: raw proprio dimensionality (ignored when the proprio
            encoder is disabled via ``model/proprio_encoder=none``).
    """
    encoder = hydra.utils.instantiate(cfg.encoder)
    if not cfg.train_encoder:
        _freeze(encoder)

    action_encoder = hydra.utils.instantiate(
        cfg.action_encoder, in_chans=action_dim, emb_dim=cfg.action_emb_dim
    )

    proprio_encoder: nn.Module | None = None
    proprio_emb_dim = 0
    if cfg.proprio_encoder is not None:
        proprio_encoder = hydra.utils.instantiate(
            cfg.proprio_encoder, in_chans=proprio_dim, emb_dim=cfg.proprio_emb_dim
        )
        proprio_emb_dim = cast(int, proprio_encoder.emb_dim)

    conditioner: ActionConditioner = hydra.utils.instantiate(
        cfg.conditioning,
        proprio_emb_dim=proprio_emb_dim,
        action_emb_dim=action_encoder.emb_dim,
    )

    predictor: nn.Module | None = None
    if cfg.predictor is not None:
        num_patches = conditioner.num_tokens(_num_base_patches(encoder, cfg.image_size))
        predictor = hydra.utils.instantiate(
            cfg.predictor,
            num_patches=num_patches,
            num_frames=cfg.num_hist,
            dim=conditioner.predictor_dim(encoder.emb_dim),
        )
        if not cfg.train_predictor:
            _freeze(predictor)

    decoder: nn.Module | None = None
    if cfg.decoder is not None:
        decoder_kwargs: dict[str, Any] = {"emb_dim": encoder.emb_dim}
        projector_cfg = getattr(cfg.encoder, "projector_config", None)
        if projector_cfg is not None and "conv_layers" in projector_cfg:
            decoder_kwargs["projector_cfg"] = projector_cfg
            log.info("Passing projector_cfg to decoder")
        decoder = hydra.utils.instantiate(cfg.decoder, _recursive_=False, **decoder_kwargs)
        if not cfg.train_decoder:
            _freeze(decoder)

    target = hydra.utils.instantiate(cfg.target)
    regularizers = {
        name: hydra.utils.instantiate(reg_cfg) for name, reg_cfg in (cfg.regularizers or {}).items()
    }

    return JEPAWorldModel(
        image_size=cfg.image_size,
        num_hist=cfg.num_hist,
        num_pred=cfg.num_pred,
        encoder=encoder,
        proprio_encoder=proprio_encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        decoder=decoder,
        conditioner=conditioner,
        target=target,
        regularizers=regularizers,
        train_encoder=cfg.train_encoder,
        train_predictor=cfg.train_predictor,
        train_decoder=cfg.train_decoder,
    )

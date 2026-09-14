"""Checkpoint format v2: per-component state_dicts + a config snapshot.

Never pickled modules — payloads are ``torch.load(weights_only=True)``-safe
(tensors, strings, and primitives only; the config travels as a YAML string).
Per-component state_dicts (rather than one flat model state_dict) keep components
independently reusable (e.g. loading a pretrained decoder or encoder alone).

Checkpoints carry a ``kind`` naming the model family; :data:`MODEL_KINDS` maps
each kind to its builder and component list, and :func:`load_model` rebuilds
any kind from the stored config. A checkpoint without a ``kind`` is a world
model.

Format v1 checkpoints (the pre-refactor layout: separate ``proprio_encoder``,
a top-level ``decoder``, ``conditioning``/``target``/``regularizers`` config
nodes) are upgraded on load: weights are shape-identical, so the upgrade is a
key remap plus a config rewrite (:func:`upgrade_v1`); a v1 ``tdmpc2``
checkpoint moves its decoder probe under ``heads`` (:func:`upgrade_v1_tdmpc2`).
A v2 ``tdmpc2`` checkpoint folds the conv trunk's input-range change into its
first conv (:func:`upgrade_v2`, an exact identity), so trained models plan as
before.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

import jepa_agent
from jepa_agent.models.base import WorldModel
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.models.tdmpc2 import build_tdmpc2

log = logging.getLogger(__name__)

FORMAT_VERSION = 3

#: The run directory's resume point: the trainers write it next to every epoch checkpoint.
LATEST_CKPT = "checkpoints/model_latest.pt"

#: JEPAWorldModel submodules checkpointed by name, when they hold state.
COMPONENTS = ("encoder", "action_encoder", "predictor", "heads", "objective")

#: TDMPC2 submodules checkpointed by name; ``heads`` only when a decoder probe was fitted.
TDMPC2_COMPONENTS = ("encoder", "predictor", "reward_head", "qs", "target_qs", "policy", "heads")


@dataclass(frozen=True)
class ModelKind:
    """One model family: how to rebuild it and which submodules to checkpoint."""

    build: Callable[[Any, int, int], WorldModel]  # (config, action_dim, proprio_dim)
    components: tuple[str, ...]


MODEL_KINDS: dict[str, ModelKind] = {
    "world_model": ModelKind(
        build=lambda cfg, action_dim, proprio_dim: build_jepa_wm(
            cfg, action_dim=action_dim, proprio_dim=proprio_dim
        ),
        components=COMPONENTS,
    ),
    "tdmpc2": ModelKind(build=build_tdmpc2, components=TDMPC2_COMPONENTS),
}


@dataclass
class Checkpoint:
    config: DictConfig
    """Resolved ``model`` config node, sufficient for the kind's builder."""

    state_dicts: dict[str, dict[str, torch.Tensor]]
    action_dim: int
    proprio_dim: int
    optim_state_dicts: dict[str, dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    kind: str = "world_model"


def _component_state_dicts(
    model: torch.nn.Module, components: tuple[str, ...]
) -> dict[str, dict[str, torch.Tensor]]:
    state_dicts = {}
    for name in components:
        module = getattr(model, name, None)
        if isinstance(module, torch.nn.Module):
            sd = module.state_dict()
            if sd:
                state_dicts[name] = sd
    return state_dicts


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    config: DictConfig,
    action_dim: int,
    proprio_dim: int,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    meta: dict[str, Any] | None = None,
    kind: str = "world_model",
) -> None:
    """Write a checkpoint in the current format.

    Args:
        config: the resolved ``model`` config node used to build ``model``.
        action_dim/proprio_dim: raw data dims, needed to rebuild the model.
        optimizers: per-component optimizers (resume only).
        meta: free-form metadata (epoch, wandb run id, ...) — primitives only.
        kind: the model family (a :data:`MODEL_KINDS` key).
    """
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "jepa_agent_version": jepa_agent.__version__,
        "kind": kind,
        "config_yaml": OmegaConf.to_yaml(config, resolve=True),
        "action_dim": int(action_dim),
        "proprio_dim": int(proprio_dim),
        "state_dicts": _component_state_dicts(model, MODEL_KINDS[kind].components),
        "optim_state_dicts": (
            {name: opt.state_dict() for name, opt in optimizers.items()} if optimizers else None
        ),
        "meta": dict(meta or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Checkpoint:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    version = payload.get("format_version")
    kind = payload.get("kind", "world_model")
    if version == 1:
        log.info("Upgrading format v1 checkpoint %s", path)
        payload = upgrade_v1(payload)
        version = 2
    if version == 2:
        log.info("Upgrading format v2 checkpoint %s", path)
        payload = upgrade_v2(payload)
        version = 3
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={version!r} (expected {FORMAT_VERSION})"
        )
    raw = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]))
    container = cast(dict[str, Any], raw)
    if kind == "world_model":
        container["encoder"] = normalize_encoder_config(container["encoder"])
    config = OmegaConf.create(container)
    assert isinstance(config, DictConfig)
    return Checkpoint(
        config=config,
        state_dicts=payload["state_dicts"],
        action_dim=payload["action_dim"],
        proprio_dim=payload["proprio_dim"],
        optim_state_dicts=payload.get("optim_state_dicts"),
        meta=payload.get("meta", {}),
        kind=kind,
    )


_PROJECTOR_NORM_STACKS = {"batch_norm_layers", "layer_norm_layers"}


def _is_projector_norm_key(key: str) -> bool:
    parts = key.split(".")
    return "projector" in parts and bool(_PROJECTOR_NORM_STACKS & set(parts))


def load_component_state(module: torch.nn.Module, state_dict: Mapping[str, Any]) -> None:
    """``load_state_dict(strict=True)`` minus one known leftover.

    ``ChannelProjector`` used to build both a BatchNorm and a LayerNorm stack and
    use one; checkpoints saved then carry the unused stack too. Its keys are
    dropped when the module has no such stack; every other key stays strict.
    """
    own = module.state_dict().keys()
    kept = {k: v for k, v in state_dict.items() if k in own or not _is_projector_norm_key(k)}
    module.load_state_dict(kept, strict=True)


def load_model(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[WorldModel, Checkpoint]:
    """Rebuild a model of any kind from the stored config and load every
    component strictly."""
    ckpt = load_checkpoint(path)
    if ckpt.kind not in MODEL_KINDS:
        raise ValueError(f"Unknown checkpoint kind {ckpt.kind!r}; known: {sorted(MODEL_KINDS)}")
    model = MODEL_KINDS[ckpt.kind].build(ckpt.config, ckpt.action_dim, ckpt.proprio_dim)
    for name, state_dict in ckpt.state_dicts.items():
        module = getattr(model, name, None)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(f"Checkpoint has state for '{name}' but the built model does not")
        load_component_state(module, state_dict)
    return model.to(device), ckpt


def load_jepa_wm(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[JEPAWorldModel, Checkpoint]:
    """:func:`load_model` for checkpoints known to hold a JEPA world model."""
    model, ckpt = load_model(path, device)
    if not isinstance(model, JEPAWorldModel):
        raise ValueError(f"Expected a world_model checkpoint, got kind {ckpt.kind!r}")
    return model, ckpt


# -- format v1 upgrade --------------------------------------------------------

_V1_CONDITIONING_TO_FUSION = {"FeatureConcat": "broadcast", "TokenConcat": "token"}
_V1_TARGET_TO_MODE = {"StopGradTarget": "stop-grad", "OnlineTarget": "online"}
_V1_DECODER_TARGETS = {
    "jepa_agent.models.decoders.VQVAE": "jepa_agent.models.VQVAEDecoder",
    "jepa_agent.models.decoders.vqvae.VQVAE": "jepa_agent.models.VQVAEDecoder",
    "jepa_agent.models.decoders.TransposedConvDecoder": "jepa_agent.models.TransposedConvDecoder",
    "jepa_agent.models.decoders.transposed_conv.TransposedConvDecoder": (
        "jepa_agent.models.TransposedConvDecoder"
    ),
}
_V1_AGG_HEADS = {
    "mean": "jepa_agent.models.AvgPoolHead",
    "flatten": "jepa_agent.models.FlattenPoolHead",
    "mlp": "jepa_agent.models.MLPPoolHead",
}
_V1_ENCODER_AGG_KEYS = ("agg_type", "agg_out_dim", "agg_mlp_hidden_dim")
_LOSSES = "jepa_agent.models.objectives"


def _class_name(target: str) -> str:
    return target.rsplit(".", 1)[-1]


_PROJECTED_DINO = "jepa_agent.models.encoders.ProjectedDinoV2Encoder"


def normalize_encoder_config(encoder: dict[str, Any]) -> dict[str, Any]:
    """Map the pre-split DINO encoder config onto the split classes.

    Older configs selected the projector twice on ``DinoV2Encoder``: a string
    (``projector: channel|global|none``) plus a ``projector_config`` node. Those
    become ``ProjectedDinoV2Encoder`` with the node under ``projector``, or the
    plain ``DinoV2Encoder`` without either key. Idempotent on current configs.
    """
    enc = dict(encoder)
    if _class_name(str(enc.get("_target_", ""))) != "DinoV2Encoder":
        return enc
    kind = enc.get("projector")
    if not isinstance(kind, str):  # already the split layout (or no projector at all)
        return enc
    del enc["projector"]
    node = enc.pop("projector_config", None)
    if kind != "none":
        enc["_target_"] = _PROJECTED_DINO
        enc["projector"] = node
        enc.pop("feature_key", None)  # projected encoders always use the patch tokens
    return enc


def _v1_agg_head(encoder: dict[str, Any], image_size: int) -> dict[str, Any]:
    """The pooling head a v1 ``aggcos`` curvature reached through ``encoder.agg``."""
    agg_type = encoder.get("agg_type", "flatten")
    target = _V1_AGG_HEADS.get(agg_type)
    if target is None:
        raise ValueError(f"Cannot upgrade v1 checkpoint: unknown encoder agg_type {agg_type!r}")
    if agg_type != "mlp":
        return {"_target_": target}
    projector_cfg = encoder.get("projector_config") or {}
    if not projector_cfg and isinstance(encoder.get("projector"), dict):
        projector_cfg = encoder["projector"]
    in_dim = projector_cfg.get("out_dim") or encoder.get("dim") or 384
    return {
        "_target_": target,
        "num_tokens": (image_size // 16) ** 2,
        "in_dim": int(in_dim),
        "out_dim": int(encoder.get("agg_out_dim") or in_dim),
        "hidden_dim": encoder.get("agg_mlp_hidden_dim"),
    }


def upgrade_v1_config(old: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a v1 ``model`` config node into the v2 layout."""
    if old.get("predictor") is None:
        raise ValueError(
            "Cannot upgrade v1 checkpoint: decoder-only models (no predictor) are unsupported"
        )
    conditioning = old.get("conditioning") or {}
    fusion = _V1_CONDITIONING_TO_FUSION[_class_name(conditioning["_target_"])]
    target_mode = _V1_TARGET_TO_MODE[_class_name((old.get("target") or {})["_target_"])]
    image_size = int(old["image_size"])

    encoder = normalize_encoder_config(
        {k: v for k, v in dict(old["encoder"]).items() if k not in _V1_ENCODER_AGG_KEYS}
    )
    if _class_name(encoder["_target_"]).endswith("DinoV2Encoder"):
        encoder["image_size"] = image_size

    predictor = dict(old["predictor"])
    predictor.update(
        num_hist=int(old["num_hist"]),
        num_pred=int(old["num_pred"]),
        fusion=fusion,
        num_action_repeat=int(conditioning.get("num_action_repeat", 1)),
    )

    heads: dict[str, Any] = {}
    losses: dict[str, Any] = {
        "pred_mse": {"_target_": f"{_LOSSES}.PredMSE", "target": target_mode, "weight": 1.0}
    }
    if old.get("decoder") is not None:
        decoder = {
            k: v
            for k, v in dict(old["decoder"]).items()
            if k not in ("quantize", "n_embed", "decay")
        }
        decoder["_target_"] = _V1_DECODER_TARGETS.get(decoder["_target_"], decoder["_target_"])
        decoder["trainable"] = bool(old.get("train_decoder", True))
        heads["decoder"] = decoder
        losses["recon_mse"] = {"_target_": f"{_LOSSES}.ReconMSE", "source": "z", "weight": 1.0}
        losses["pred_recon_mse"] = {
            "_target_": f"{_LOSSES}.ReconMSE",
            "source": "z_pred",
            "weight": 0.0,
        }
    for name, reg in (old.get("regularizers") or {}).items():
        kind = _class_name(reg["_target_"])
        if kind == "VICReg":
            losses["var"] = {
                "_target_": f"{_LOSSES}.Var",
                "weight": float(reg.get("std_coeff", 10.0)),
            }
            losses["covar"] = {
                "_target_": f"{_LOSSES}.Covar",
                "weight": float(reg.get("cov_coeff", 1.0)),
            }
        elif kind == "Curvature":
            curv: dict[str, Any] = {"_target_": f"{_LOSSES}.Curv", "weight": float(reg["weight"])}
            if reg.get("mode") == "aggcos":
                heads["agg"] = _v1_agg_head(dict(old["encoder"]), image_size)
                curv["head"] = "agg"
            losses["curv"] = curv
        else:
            raise ValueError(f"Cannot upgrade v1 checkpoint: unknown regularizer {name!r} ({kind})")

    return {
        "encoder": encoder,
        "predictor": predictor,
        "action_encoder": dict(old["action_encoder"]),
        "proprio_encoder": (
            None if old.get("proprio_encoder") is None else dict(old["proprio_encoder"])
        ),
        "heads": heads,
        "objective": {"_target_": f"{_LOSSES}.Objective", "losses": losses},
        "image_size": image_size,
        "fusion": fusion,
        "num_proprio_repeat": int(conditioning.get("num_proprio_repeat", 1)),
        "action_emb_dim": int(old["action_emb_dim"]),
        "proprio_emb_dim": int(old["proprio_emb_dim"]),
        "train_encoder": bool(old.get("train_encoder", True)),
        # v1 stepped the action encoder together with the predictor
        "train_action_encoder": bool(old.get("train_predictor", True)),
        "train_predictor": bool(old.get("train_predictor", True)),
    }


def upgrade_v1_state_dicts(
    old: dict[str, dict[str, torch.Tensor]], *, has_agg_head: bool
) -> dict[str, dict[str, torch.Tensor]]:
    """Remap v1 component state dicts onto the v2 module tree.

    Weights are shape-identical; only prefixes move. The VQ codebook buffers
    are dropped (the quantizer is gone), and so are the encoder's pooling head
    weights unless the upgraded config gives them an ``agg`` head.
    """
    new: dict[str, dict[str, torch.Tensor]] = {}
    encoder: dict[str, torch.Tensor] = {}
    heads: dict[str, torch.Tensor] = {}
    for key, value in old.get("encoder", {}).items():
        if key.startswith("agg_mlp."):
            if has_agg_head:
                heads["agg.mlp." + key[len("agg_mlp.") :]] = value
        elif key.startswith("agg_post_norm."):
            if has_agg_head:
                heads["agg.norm." + key[len("agg_post_norm.") :]] = value
        else:
            encoder["visual." + key] = value
    for key, value in old.get("proprio_encoder", {}).items():
        encoder["proprio." + key] = value
    for key, value in old.get("decoder", {}).items():
        if not key.startswith("quantize_b."):
            heads["decoder." + key] = value
    if encoder:
        new["encoder"] = encoder
    if heads:
        new["heads"] = heads
    for name in ("action_encoder", "predictor"):
        if name in old:
            new[name] = dict(old[name])
    return new


def upgrade_v1(payload: dict[str, Any]) -> dict[str, Any]:
    """A v1 payload -> the equivalent v2 payload (config and state dicts)."""
    kind = payload.get("kind", "world_model")
    if kind == "tdmpc2":
        return upgrade_v1_tdmpc2(payload)
    if kind != "world_model":
        raise ValueError(f"Cannot upgrade v1 checkpoint of kind {kind!r}")
    old_cfg = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]), resolve=True)
    new_cfg = upgrade_v1_config(cast(dict[str, Any], old_cfg))
    new_state = upgrade_v1_state_dicts(
        payload["state_dicts"], has_agg_head="agg" in new_cfg["heads"]
    )
    optim = payload.get("optim_state_dicts")
    if optim is not None:
        # v1 stepped the action and proprio tokenizers together; that state
        # cannot be split over the two groups they have now, so it is dropped.
        optim = {
            name: state
            for name, state in optim.items()
            if name in ("encoder", "predictor", "decoder")
        }
    return {
        **payload,
        "format_version": 2,
        "config_yaml": OmegaConf.to_yaml(OmegaConf.create(new_cfg)),
        "state_dicts": new_state,
        "optim_state_dicts": optim,
    }


def upgrade_v1_tdmpc2(payload: dict[str, Any]) -> dict[str, Any]:
    """A v1 ``tdmpc2`` payload -> v2, weights preserved.

    The encoder becomes ``TDMPC2Encoder`` over a ``trunk``: the pre-trunk conv
    encoder's stack moves under ``trunk`` as a ``ConvTrunk``, the DINO encoder's
    ``backbone`` (its pre-split config normalized) becomes the trunk. The
    ``dynamics`` node and component become the ``predictor``, an ``MLPPredictor``
    with a SimNorm output. The fused
    proprioception was the dataset loaders' zero placeholder (width 1), so its
    dead input column is dropped from the projection. The decoder probe becomes
    the ``heads.decoder`` node and the ``heads`` component (``decoder.*`` keys),
    its target remapped from the removed ``models.decoders`` module.
    """
    raw = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]), resolve=True)
    cfg = cast(dict[str, Any], raw)
    state = dict(payload["state_dicts"])

    enc = cfg["encoder"]
    enc_name = _class_name(enc["_target_"])
    if enc_name in (
        "ConvEncoder",
        "TDMPC2Encoder",
    ):  # the pre-trunk conv encoder and its pre-split name
        trunk: dict[str, Any] = {
            "_target_": "jepa_agent.models.tdmpc2.ConvTrunk",
            "image_size": int(cfg["image_size"]),
            "num_channels": int(enc.get("num_channels", 32)),
            "shift_pad": int(enc.get("shift_pad", 3)),
        }
        moved: tuple[str, ...] = ("conv.", "aug.")
        strip = ""
    elif enc_name in ("DinoEncoder", "TDMPC2DinoEncoder", "TokenEncoder"):
        trunk = normalize_encoder_config(enc["backbone"])
        moved = ("backbone.",)
        strip = "backbone."
    else:
        raise ValueError(f"Cannot upgrade v1 tdmpc2 checkpoint: unknown encoder {enc_name!r}")
    cfg["encoder"] = {
        "_target_": "jepa_agent.models.tdmpc2.TDMPC2Encoder",
        "enc_dim": int(enc.get("enc_dim", 256)),
        "trunk": trunk,
    }
    enc_state = {
        ("trunk." + k[len(strip) :] if k.startswith(moved) else k): v
        for k, v in state["encoder"].items()
    }
    proprio_dim = int(payload["proprio_dim"])
    if proprio_dim:
        if proprio_dim != 1:
            raise ValueError(
                f"Cannot upgrade v1 tdmpc2 checkpoint: it fused {proprio_dim}-d proprioception, "
                "and TD-MPC2 now sees pixels only"
            )
        weight = enc_state["project.0.weight"]
        enc_state["project.0.weight"] = weight[:, :-proprio_dim].clone()
    state["encoder"] = enc_state

    dynamics = cfg.pop("dynamics")
    cfg["predictor"] = {
        "_target_": "jepa_agent.models.predictors.MLPPredictor",
        "mlp_dim": int(dynamics.get("mlp_dim", 512)),
        "out_act": {
            "_target_": "jepa_agent.models.tdmpc2.SimNorm",
            "dim": int(cfg.get("simnorm_dim", 8)),
        },
    }
    state["predictor"] = state.pop("dynamics")

    decoder = cfg.pop("decoder", None)
    if decoder is not None:
        decoder["_target_"] = _V1_DECODER_TARGETS.get(decoder["_target_"], decoder["_target_"])
        cfg.setdefault("heads", {})["decoder"] = decoder
    if "decoder" in state:
        state["heads"] = {"decoder." + k: v for k, v in state.pop("decoder").items()}
    return {
        **payload,
        "format_version": 2,
        "config_yaml": OmegaConf.to_yaml(OmegaConf.create(cfg)),
        "state_dicts": state,
    }


# -- format v2 upgrade --------------------------------------------------------

_CONV1_WEIGHT, _CONV1_BIAS = "trunk.conv.0.weight", "trunk.conv.0.bias"


def upgrade_v2(payload: dict[str, Any]) -> dict[str, Any]:
    """A v2 payload -> the equivalent v3 payload.

    v3 changes one thing: the TD-MPC2 conv trunk feeds its convs the original's
    [-0.5, 0.5] (``0.5 * x`` on the shared [-1, 1] frames) instead of ``x - 0.5``.
    For a trained trunk that is an affine change of the first conv's input,
    ``v = 2u - 0.5``, so ``W * v + b == (2W) * u + (b - 0.5 * sum(W))``: the
    weights fold exactly (that conv has no padding, and the shift window never
    leaves the replicate-padded frame). The encoder's optimizer state is
    dropped: its moments belong to the old parametrization. Other kinds and
    non-conv trunks are unchanged.
    """
    state = payload["state_dicts"]
    optim = payload.get("optim_state_dicts")
    if payload.get("kind") == "tdmpc2" and _CONV1_WEIGHT in state["encoder"]:
        enc = dict(state["encoder"])
        weight, bias = enc[_CONV1_WEIGHT], enc[_CONV1_BIAS]
        enc[_CONV1_WEIGHT] = 2.0 * weight
        enc[_CONV1_BIAS] = bias - 0.5 * weight.sum(dim=(1, 2, 3))
        state = {**state, "encoder": enc}
        if optim is not None:
            optim = {name: opt for name, opt in optim.items() if name != "encoder"}
    return {
        **payload,
        "format_version": FORMAT_VERSION,
        "state_dicts": state,
        "optim_state_dicts": optim,
    }

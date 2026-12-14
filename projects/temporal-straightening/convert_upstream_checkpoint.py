"""Convert an upstream temporal-straightening run into a jepa-agent checkpoint.

The upstream repository (the paper's code) saves ``checkpoints/model_latest.pth``
as pickled modules next to a resolved ``hydra.yaml``. This script unpickles the
run without importing the upstream code, maps each component's weights onto the
jepa-agent module tree, verifies the mapping with a strict ``load_state_dict``
and writes a format-2 checkpoint that ``load_jepa_wm`` reads.

Supported encoders: DINOv2 patch tokens with the channel or the global projector,
the from-scratch spatial ResNet and the from-scratch global ResNet. The
curvature term and, for pooled curvature, the MLP pooling head follow
``training.straighten`` in the run config. The projector's batch-norm layers,
which upstream registers but never runs under ``norm_type: layer``, are dropped
after a check that their buffers are untouched.

usage:
    python projects/temporal-straightening/convert_upstream_checkpoint.py \
        <run dir> <template config.json> <out.pt>

``<template config.json>`` is the exported config of a jepa-agent checkpoint of
the same environment (for example the Hub ``dino_channel-base`` export); it
supplies the predictor, decoder and embedding nodes that every upstream run
shares; the script checks them against the run's ``hydra.yaml`` and refuses on
a mismatch. The unpickler maps unknown classes to stubs but still runs the
pickle protocol, so convert only runs you trust.
"""

# Copyright (c) 2026 Agentic Learning AI Lab, New York University (MIT; see LICENSE).

import collections
import json
import os
import pickle
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.checkpoint import load_jepa_wm, save_checkpoint


class Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_state"] = state


ALLOWED = ("torch", "collections", "builtins", "numpy", "_codecs", "copyreg", "omegaconf", "typing")


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ALLOWED:
            return super().find_class(module, name)
        return type(name, (Stub,), {"__module__": module})


class PM:
    Unpickler = Unpickler
    load = staticmethod(pickle.load)
    __name__ = "stubpickle"


def flatten(mod, prefix=""):
    out = collections.OrderedDict()
    d = getattr(mod, "__dict__", {})
    nps = d.get("_non_persistent_buffers_set")
    nps = nps if isinstance(nps, (set, frozenset, list, tuple)) else ()
    for k, v in (d.get("_parameters") or {}).items():
        if v is not None:
            out[prefix + k] = v.detach().clone()
    for k, v in (d.get("_buffers") or {}).items():
        if v is not None and k not in nps:
            out[prefix + k] = v.clone()
    for k, v in (d.get("_modules") or {}).items():
        if v is not None:
            out.update(flatten(v, prefix + k + "."))
    return out


def load_upstream(path):
    d = torch.load(path, map_location="cpu", weights_only=False, pickle_module=PM)
    return {k: flatten(v) for k, v in d.items() if isinstance(v, Stub)}, {
        k: v for k, v in d.items() if not isinstance(v, Stub)
    }


GLOBAL_CONV = [{"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 384, "out_dim": 384}] * 3


def encoder_node(enc, hf_encoder):
    if enc == "projchannel":
        return hf_encoder
    if enc == "projglobal":
        return {
            "_target_": "jepa_agent.models.encoders.ProjectedDinoV2Encoder",
            "name": "dinov2_vits14",
            "image_size": 224,
            "projector_out_dim": 384,
            "hidden_dim": 384,
            "projector_target_hw": 1,
            "projector": {
                "_target_": "jepa_agent.models.encoders.GlobalProjector",
                "in_dim": 384,
                "out_dim": 384,
                "hidden": 384,
                "pool_hw": 1,
                "conv_layers": GLOBAL_CONV,
            },
        }
    if enc == "resnetplus":
        return {"_target_": "jepa_agent.models.encoders.ResNetSpatial", "dim": 8, "image_size": 224}
    if enc == "resnet":
        return {"_target_": "jepa_agent.models.encoders.SmallResNet", "dim": 384}
    raise ValueError(enc)


def main():
    folder, hf_cfg, out = sys.argv[1:4]
    name = os.path.basename(folder.rstrip("/"))
    import yaml

    hy = yaml.safe_load(Path(folder, "hydra.yaml").read_text())
    env = hy["env"]["save_name"] if "save_name" in hy["env"] else hy["env"]["name"]
    st = hy["training"]["straighten"]
    straighten = (
        "strFalse"
        if st in (False, "false", None)
        else ("aggmlpcos" + st[len("aggcos") :] if str(st).startswith("aggcos") else str(st))
    )
    e = hy["encoder"]
    tgt = e["_target_"].rsplit(".", 1)[-1]
    enc = {
        "DinoV2Encoder": {"channel": "projchannel", "global": "projglobal"}.get(e.get("projector")),
        "ResNetSpatial": "resnetplus",
        "SmallResNet": "resnet",
    }[tgt]
    dim = str(e.get("dim") or e.get("projector_out_dim") or 384)
    comps, values = load_upstream(f"{folder}/checkpoints/model_latest.pth")
    hf = json.loads(Path(hf_cfg).read_text())
    cfg = hf["model"]
    action_dim, proprio_dim = hf["action_dim"], hf["proprio_dim"]
    cfg["encoder"] = encoder_node(enc, cfg["encoder"])
    pooled = straighten.startswith("aggmlpcos")
    if straighten != "strFalse":
        weight = float(straighten.replace("aggmlpcos", "").replace("cos", ""))
        if pooled:
            cfg["heads"]["agg"] = {
                "_target_": "jepa_agent.models.MLPPoolHead",
                "num_tokens": 196,
                "in_dim": int(dim),
                "out_dim": 128,
                "hidden_dim": 512,
            }
        cfg["objective"]["losses"]["curv"] = {
            "_target_": "jepa_agent.models.objectives.Curv",
            "weight": weight,
            "head": "agg" if pooled else None,
        }
    new = {"encoder": {}, "heads": {}}
    dropped = []
    for k, v in comps["encoder"].items():
        if k.startswith("agg_mlp."):
            if pooled:
                new["heads"]["agg.mlp." + k[len("agg_mlp.") :]] = v
            else:
                dropped.append(k)
        elif k.startswith("agg_post_norm."):
            if pooled:
                new["heads"]["agg.norm." + k[len("agg_post_norm.") :]] = v
            else:
                dropped.append(k)
        elif k.startswith("projector.batch_norm_layers."):
            fresh = (
                (k.endswith("num_batches_tracked") and int(v) == 0)
                or (k.endswith(("weight", "running_var")) and bool(torch.all(v == 1)))
                or (k.endswith(("bias", "running_mean")) and bool(torch.all(v == 0)))
            )
            if not fresh:
                raise ValueError(f"{k} was trained; the run did not use norm_type=layer")
            dropped.append(k)
        else:
            new["encoder"]["visual." + k] = v
    for k, v in comps["proprio_encoder"].items():
        new["encoder"]["proprio." + k] = v
    for k, v in comps["decoder"].items():
        if not k.startswith("quantize_b."):
            new["heads"]["decoder." + k] = v
        else:
            dropped.append(k)
    for n in ("action_encoder", "predictor"):
        new[n] = dict(comps[n])
    model = build_jepa_wm(OmegaConf.create(cfg), action_dim=action_dim, proprio_dim=proprio_dim)
    ok = True
    for n, sd in new.items():
        try:
            getattr(model, n).load_state_dict(sd, strict=True)
        except Exception as e:
            ok = False
            print(f"  {n}: STRICT LOAD FAILED: {str(e)[:1500]}")
    print(
        f"{name}: env={env} enc={enc} straighten={straighten} epoch={values.get('epoch')} "
        f"tensors={ {n: len(sd) for n, sd in new.items()} } dropped={len(dropped)} "
        f"{'OK' if ok else 'FAILED'}"
    )
    if not ok:
        sys.exit(1)
    # the shared nodes come from the template; they must agree with the run's own config
    mismatches = []
    for key, mine, theirs in (
        ("predictor.depth", cfg["predictor"]["depth"], hy["predictor"]["depth"]),
        ("predictor.heads", cfg["predictor"]["heads"], hy["predictor"]["heads"]),
        ("predictor.mlp_dim", cfg["predictor"]["mlp_dim"], hy["predictor"]["mlp_dim"]),
        ("predictor.dropout", cfg["predictor"]["dropout"], hy["predictor"]["dropout"]),
        ("predictor.num_hist", cfg["predictor"]["num_hist"], hy["num_hist"]),
        ("predictor.num_pred", cfg["predictor"]["num_pred"], hy["num_pred"]),
        ("action_emb_dim", cfg["action_emb_dim"], hy["action_emb_dim"]),
        ("proprio_emb_dim", cfg["proprio_emb_dim"], hy["proprio_emb_dim"]),
        ("image_size", cfg["image_size"], hy["img_size"]),
        ("decoder.channel", cfg["heads"]["decoder"]["channel"], hy["decoder"]["channel"]),
        (
            "decoder.n_res_block",
            cfg["heads"]["decoder"]["n_res_block"],
            hy["decoder"]["n_res_block"],
        ),
        (
            "decoder.n_res_channel",
            cfg["heads"]["decoder"]["n_res_channel"],
            hy["decoder"]["n_res_channel"],
        ),
    ):
        if mine != theirs:
            mismatches.append(f"{key}: template {mine!r}, run {theirs!r}")
    if mismatches:
        raise ValueError(
            "template config disagrees with the run's hydra.yaml: " + "; ".join(mismatches)
        )
    epoch = values.get("epoch")
    meta = {
        "frameskip": int(hy["frameskip"]),
        "source": name,
        "converted_from": str(Path(folder).resolve()),
        "dropped_keys": dropped,
    }
    if epoch is not None:
        meta["epoch"] = int(epoch)
    save_checkpoint(
        out,
        model,
        config=OmegaConf.create(cfg),
        action_dim=action_dim,
        proprio_dim=proprio_dim,
        meta=meta,
    )
    m2, _ = load_jepa_wm(out)
    same = all(
        torch.equal(a, b)
        for (_, a), (_, b) in zip(model.state_dict().items(), m2.state_dict().items(), strict=True)
    )
    if not same:
        raise RuntimeError(f"{out} does not reload to the converted weights")
    print(f"  saved {out} (epoch {epoch}, frameskip {meta['frameskip']})")


if __name__ == "__main__":
    main()

"""Exported weights: a checkpoint's model as safetensors plus a JSON config.

An export directory holds ``model.safetensors`` — the state dict of the model
the checkpoint rebuilds (the same keys ``JEPAWorldModel.state_dict()`` uses;
what the load drops, e.g. a legacy projector's unused norm stack, is not
exported), tensors only, no optimizer or resume state — and ``config.json``:
the model config that rebuilds the world model, plus provenance from the
checkpoint (its sha256, env, epoch, frameskip, git commit, and dataset) and a
``sha256`` map of the export's own files, which publishing to the Hub
(:func:`jepa_agent.hub.push_model`) verifies. :func:`load_jepa_wm` accepts
such a directory like a checkpoint file, directly or as an ``hf://`` model
repo.

Everything is read from the checkpoint itself, so :func:`export_weights` — the
one function behind both the CLI below and the trainer's end-of-run export
(``training.export_weights``) — is deterministic: the same checkpoint exports
to identical bytes. Training checkpoints stay ``torch.save``; an export is not
resumable.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from jepa_agent.data.stats import as_lists, as_tensors
from jepa_agent.hub import (
    CONFIG_FILE,
    EXPORT_FORMAT_VERSION,
    WEIGHTS_FILE,
    check_model_config,
    sha256_file,
)
from jepa_agent.models.checkpoint import Checkpoint, load_checkpoint, rebuild_model

log = logging.getLogger(__name__)

#: safetensors header metadata, stable by construction; ``format`` names the
#: file family for readers that never open ``config.json`` (e.g. jepa.cpp).
METADATA = {"format": "jepa-agent"}

#: checkpoint ``meta`` keys copied into ``config.json``'s provenance.
PROVENANCE_KEYS = ("env", "epoch", "frameskip", "git_commit", "dataset")


def _unflatten(tensors: dict[str, Tensor]) -> dict[str, dict[str, Tensor]]:
    """Split ``encoder.visual.weight`` back into per-component state dicts."""
    state_dicts: dict[str, dict[str, Tensor]] = {}
    for key, tensor in tensors.items():  # component names never contain a dot
        name, _, inner = key.partition(".")
        state_dicts.setdefault(name, {})[inner] = tensor
    return state_dicts


def export_weights(checkpoint_path: str | Path, out_dir: str | Path) -> Path:
    """Write ``out_dir/model.safetensors`` + ``config.json`` from a training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    ckpt = load_checkpoint(checkpoint_path)
    if ckpt.kind != "world_model":
        # config.json records no kind, so load_export would rebuild a world model from it
        raise ValueError(
            f"Only world_model checkpoints export; {checkpoint_path} holds kind {ckpt.kind!r}"
        )
    # the model the checkpoint rebuilds — what load_jepa_wm builds — is what
    # gets exported, so the two can never disagree
    model = rebuild_model(ckpt)
    # imported here: loading a plain checkpoint goes through this module and must
    # not need safetensors, which only the train extra installs
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # sorted keys: the writer is order-stable, so the same checkpoint exports
    # to identical bytes
    save_file(
        {key: tensor.detach().contiguous() for key, tensor in sorted(model.state_dict().items())},
        out_dir / WEIGHTS_FILE,
        metadata=METADATA,
    )

    config = {
        "format_version": EXPORT_FORMAT_VERSION,
        "jepa_agent_version": ckpt.jepa_agent_version,
        "model": OmegaConf.to_container(ckpt.config, resolve=True),
        "action_dim": ckpt.action_dim,
        "proprio_dim": ckpt.proprio_dim,
        # what push_model uploads and fetch_model verifies: the digests of the
        # files named here, written after the files themselves
        "sha256": {WEIGHTS_FILE: sha256_file(out_dir / WEIGHTS_FILE)},
        "checkpoint": {
            "sha256": sha256_file(checkpoint_path),
            **{key: ckpt.meta[key] for key in PROVENANCE_KEYS if key in ckpt.meta},
        },
    }
    if ckpt.norm_stats is not None:
        # the statistics the planner scales actions and proprio with
        config["norm_stats"] = as_lists(ckpt.norm_stats)
    # keys in the config's own order, not sorted: a ConcatEncoder routes channels and
    # orders tokens by the order of its parts
    (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n")
    log.info("Exported %s to %s", checkpoint_path.name, out_dir)
    return out_dir


def is_export_dir(path: str | Path) -> bool:
    """An export directory: both files of the pair :func:`export_weights` writes."""
    path = Path(path)
    return (path / WEIGHTS_FILE).is_file() and (path / CONFIG_FILE).is_file()


def load_export(path: str | Path) -> Checkpoint:
    """The export directory's model as a :class:`Checkpoint` (no optimizer state).

    The model node is validated before anything is built from it
    (:func:`jepa_agent.hub.check_model_config`): an export's ``config.json``
    is published data the repo's writer can change — the sha256 map it records
    covers the weights, not the config — and what that config names is
    instantiated, so only classes inside the ``jepa_agent.`` package and
    strings without hydra interpolations load. A ``.pt`` training checkpoint
    loads without this check: it is a file only our trainer writes, whose
    config records what it built. The fields beside the model node
    (provenance, the package version, the dims) are read as data below and
    never instantiated.
    """
    from safetensors.torch import load_file

    path = Path(path)
    config = json.loads((path / CONFIG_FILE).read_text())
    version = config.get("format_version")
    if version != EXPORT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported export format_version={version!r} (expected {EXPORT_FORMAT_VERSION})"
        )
    check_model_config(config["model"])
    # built from the plain JSON the check just accepted, so the config carries
    # no interpolation left to resolve when the builder reads it
    model_cfg = OmegaConf.create(config["model"])
    assert isinstance(model_cfg, DictConfig)
    provenance = config["checkpoint"]
    return Checkpoint(
        config=model_cfg,
        state_dicts=_unflatten(load_file(path / WEIGHTS_FILE)),
        action_dim=int(config["action_dim"]),
        proprio_dim=int(config["proprio_dim"]),
        jepa_agent_version=config.get("jepa_agent_version"),
        meta={key: provenance[key] for key in PROVENANCE_KEYS if key in provenance},
        norm_stats=as_tensors(stats) if (stats := config.get("norm_stats")) is not None else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa_agent.models.export", description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="a training checkpoint, e.g. model_latest.pt")
    parser.add_argument("out_dir", type=Path, help="directory to write the export into")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(export_weights(args.checkpoint, args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from training_helpers import smoke_train_cfg, stub_dino_hub  # noqa: E402

from jepa_agent.hub import CONFIG_FILE, WEIGHTS_FILE, sha256_file  # noqa: E402
from jepa_agent.models import ConcatEncoder, build_jepa_wm  # noqa: E402
from jepa_agent.models.checkpoint import load_jepa_wm, save_checkpoint  # noqa: E402
from jepa_agent.models.export import export_weights  # noqa: E402
from jepa_agent.models.export import main as export_cli  # noqa: E402

ACTION_DIM, PROPRIO_DIM = 2, 2
META = {
    "epoch": 3,
    "frameskip": 2,
    "git_commit": "0" * 40,
    "dataset": {"path": "data/point_maze", "repo": "org/jepa-agent-point-maze", "revision": "v1"},
}

# dims small enough to build and forward a model per test, shared by the
# composed configs below
TINY = [
    "model.predictor.num_hist=2",
    "model.predictor.num_pred=1",
    "model.predictor.depth=1",
    "model.predictor.heads=2",
    "model.predictor.mlp_dim=32",
    "model.action_emb_dim=4",
    "model.proprio_emb_dim=3",
]
# the composed model these tests run on: a real config — every ``_target_``
# inside jepa_agent, a from-scratch encoder (no torch.hub, no pretrained
# download) at small dims, so its exports are what a real run would write
MODEL_OVERRIDES = [
    "+model=jepa_wm",
    "model/encoder=resnet_spatial",
    "model.encoder.dim=8",
    "model.image_size=224",  # the VQVAE decoder reconstructs 224px frames
    *TINY,
    "model.heads.decoder.channel=32",
    "model.heads.decoder.n_res_block=1",
    "model.heads.decoder.n_res_channel=8",
]


@pytest.fixture(scope="module")
def cfg():
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name="config", overrides=MODEL_OVERRIDES)


@pytest.fixture(scope="module")
def model(cfg):
    return build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, cfg, model):
    path = tmp_path_factory.mktemp("run") / "checkpoints" / "model_latest.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        meta=META,
    )
    return path


def test_export_writes_both_files(checkpoint, tmp_path):
    out = export_weights(checkpoint, tmp_path / "export")
    assert out == tmp_path / "export"
    assert (out / "model.safetensors").is_file() and (out / "config.json").is_file()


def test_export_is_deterministic(checkpoint, tmp_path):
    export_weights(checkpoint, tmp_path / "one")
    export_weights(checkpoint, tmp_path / "two")
    for name in ("model.safetensors", "config.json"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_config_json_fields(checkpoint, tmp_path):
    out = export_weights(checkpoint, tmp_path / "export")
    config = json.loads((out / "config.json").read_text())
    assert config["format_version"] == 1
    assert config["action_dim"] == ACTION_DIM and config["proprio_dim"] == PROPRIO_DIM
    assert config["model"]["predictor"]["num_hist"] == 2  # the rebuildable model node
    assert "heads" in config["model"] and "decoder" in config["model"]["heads"]
    assert config["checkpoint"] == {"sha256": sha256_file(checkpoint), **META}
    # the digests push_model verifies and fetch_model checks after download
    assert config["sha256"] == {WEIGHTS_FILE: sha256_file(out / WEIGHTS_FILE)}


def test_safetensors_are_the_model_state_dict(checkpoint, model, tmp_path):
    out = export_weights(checkpoint, tmp_path / "export")
    tensors = load_file(out / "model.safetensors")
    assert tensors and all(isinstance(t, torch.Tensor) for t in tensors.values())
    # the keys are the rebuilt model's own, values included
    state = model.state_dict()
    assert set(tensors) == set(state)
    assert all(torch.equal(tensors[key], state[key]) for key in state)


def test_export_carries_frameskip_for_the_planner(checkpoint, tmp_path):
    """planning/runner.py reads frameskip from checkpoint meta when the plan
    config leaves it null; an export directory carries it like a checkpoint file."""
    out = export_weights(checkpoint, tmp_path / "export")
    config = json.loads((out / "config.json").read_text())
    assert config["checkpoint"]["frameskip"] == META["frameskip"]
    _model, ckpt = load_jepa_wm(out)
    assert ckpt.meta.get("frameskip") == META["frameskip"]


def test_export_carries_the_normalization_statistics(cfg, model, tmp_path):
    """The planner scales actions and proprio with the checkpoint's statistics;
    an export carries them in config.json like a checkpoint file does."""
    stats = {
        "action_mean": torch.tensor([0.1, -0.2]),
        "action_std": torch.tensor([1.5, 2.0]),
        "state_mean": torch.zeros(3),
        "state_std": torch.ones(3),
        "proprio_mean": torch.full((PROPRIO_DIM,), 0.5),
        "proprio_std": torch.full((PROPRIO_DIM,), 2.5),
    }
    path = tmp_path / "checkpoints" / "model_latest.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        norm_stats=stats,
    )
    out = export_weights(path, tmp_path / "export")
    config = json.loads((out / "config.json").read_text())
    assert config["norm_stats"]["action_std"] == [1.5, 2.0]
    _model, ckpt = load_jepa_wm(out)
    assert ckpt.norm_stats is not None
    assert all(torch.equal(ckpt.norm_stats[key], stats[key]) for key in stats)


def test_export_drops_a_legacy_projectors_unused_norm_stack(tmp_path, monkeypatch):
    """A checkpoint from before the projector fix carries the unused norm stack
    alongside the live one; the export is the rebuilt model's state dict —
    what load_jepa_wm builds — without it."""
    stub_dino_hub(monkeypatch)
    cfg = smoke_train_cfg()
    with open_dict(cfg):
        cfg.model.encoder = {
            "_target_": "jepa_agent.models.encoders.ProjectedDinoV2Encoder",
            "name": "dinov2_vits14",
            "image_size": 32,
            "projector": {
                "_target_": "jepa_agent.models.encoders.projectors.ChannelProjector",
                "in_dim": 384,
                "out_dim": 8,
                "norm_type": "layer",
                "conv_layers": [
                    {"kernel_size": 3, "stride": 1, "padding": 1, "in_dim": 384, "out_dim": 8}
                ],
            },
        }
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, model, config=cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)

    # the shape checkpoints had then: both norm stacks under the projector
    payload = torch.load(path, weights_only=True)
    encoder_sd = dict(payload["state_dicts"]["encoder"])
    for i in range(1):  # one conv layer, one BatchNorm2d per layer
        for key, width in (
            ("weight", 8),
            ("bias", 8),
            ("running_mean", 8),
            ("running_var", 8),
            ("num_batches_tracked", ()),
        ):
            encoder_sd[f"visual.projector.batch_norm_layers.{i}.{key}"] = torch.zeros(width)
    payload["state_dicts"]["encoder"] = encoder_sd
    torch.save(payload, path)

    out = export_weights(path, tmp_path / "export")
    tensors = load_file(out / "model.safetensors")
    assert not any("batch_norm_layers" in key for key in tensors)

    rebuilt, _ = load_jepa_wm(path)  # the load drops the same stack
    reference = rebuilt.state_dict()
    assert set(tensors) == set(reference)
    assert all(torch.equal(tensors[key], reference[key]) for key in reference)


def test_load_jepa_wm_from_export_dir_matches_the_checkpoint(cfg, checkpoint, tmp_path):
    out = export_weights(checkpoint, tmp_path / "export")
    from_export, export_ckpt = load_jepa_wm(out)
    from_ckpt, _ = load_jepa_wm(checkpoint)

    assert export_ckpt.meta == META  # provenance survives the export
    assert export_ckpt.optim_state_dicts is None  # weights only, never resumable
    assert from_export.num_hist == from_ckpt.num_hist

    g = torch.Generator().manual_seed(0)
    size = cfg.model.image_size  # the VQVAE decoder scores its frames at this size
    obs = {
        "visual": torch.rand(2, 3, 3, size, size, generator=g),
        "proprio": torch.rand(2, 3, PROPRIO_DIM, generator=g),
    }
    act = torch.rand(2, 3, ACTION_DIM, generator=g)
    from_export.eval()
    from_ckpt.eval()
    out_export = from_export(obs, act)
    out_ckpt = from_ckpt(obs, act)
    for a, b in (
        (out_export.z, out_ckpt.z),
        (out_export.z_pred, out_ckpt.z_pred),
        (out_export.loss, out_ckpt.loss),
    ):
        assert torch.equal(a, b)
    assert torch.equal(from_export.decode(out_export.z), from_ckpt.decode(out_ckpt.z))


# every encoder option of the model group, with the overrides that keep it
# offline and small: the dino ones build on the stubbed hub backbone, resnet18
# without its pretrained weights, the from-scratch ones at small dims
ENCODER_OVERRIDES = {
    "dino": [],
    "dino_cls": [],
    "dino_global": [],
    "dino_channel": [],
    "dino_2view": [],  # at 32 px: two 2x2 grids
    "dino_2view_pool2": [],  # each grid pooled to one token
    "resnet18": ["model.encoder.pretrained=false"],
    "small_resnet": ["model.encoder.dim=16"],
    "resnet_spatial": ["model.encoder.dim=8"],
    "small_resnet_gem": ["model.encoder.dim=16"],
}
# the decoderless recipe: no 224px frames to reconstruct, so the sweep runs at 32
LATENT = ["model/head@model.heads.decoder=none", "model/objective=latent"]


@pytest.mark.parametrize("encoder", ENCODER_OVERRIDES)
def test_every_composed_model_config_loads_from_its_export(encoder, tmp_path, monkeypatch):
    """The load-side validation refuses nothing a real config composes: every
    encoder option builds, exports and reloads — strict weights, same
    parameters. The round-trip test above covers the decoder recipe; this one
    covers every encoder the group offers, the configs a Hub export will
    actually carry."""
    stub_dino_hub(monkeypatch)  # the dino options, when the encoder is one
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                *LATENT,
                "model.image_size=32",
                *TINY,
                f"model/encoder={encoder}",
                *ENCODER_OVERRIDES[encoder],
            ],
        )
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(
        ckpt_path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        meta=META,
    )
    from_export, export_ckpt = load_jepa_wm(export_weights(ckpt_path, tmp_path / "export"))
    assert export_ckpt.meta == META  # provenance survives for every config
    for (name, tensor), (ref_name, ref) in zip(
        from_export.state_dict().items(), model.state_dict().items(), strict=True
    ):
        assert name == ref_name and torch.equal(tensor, ref)


def test_an_export_keeps_the_order_of_a_concat_encoders_parts(tmp_path, monkeypatch):
    """A ConcatEncoder takes its parts in the order the config lists them, so a model
    whose views are listed wrist first reloads wrist first, not sorted to side first."""
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm_2view",
                *TINY,
                "~model.encoder.channels",
                "+model.encoder.channels={wrist: 3, side: 3}",
            ],
        )
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    views = model.encoder.visual
    assert isinstance(views, ConcatEncoder) and views.part_names == ("wrist", "side")
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(
        ckpt_path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        meta=META,
    )
    out = export_weights(ckpt_path, tmp_path / "export")
    config = json.loads((out / CONFIG_FILE).read_text())
    assert list(config["model"]["encoder"]["channels"]) == ["wrist", "side"]
    from_export, _ = load_jepa_wm(out)
    views = from_export.encoder.visual
    assert isinstance(views, ConcatEncoder) and views.part_names == ("wrist", "side")


def test_load_jepa_wm_resolves_an_hf_model_path(checkpoint, tmp_path, monkeypatch):
    """An ``hf://`` model path resolves to its snapshot — the export directory —
    and loads the same model the checkpoint does; datasets keep their own
    meaning for ``hf://``, the caller picks the repo type."""
    import huggingface_hub

    out = export_weights(checkpoint, tmp_path / "export")
    commit = "b" * 40
    snap = tmp_path / "hub" / "models--org--jepa-agent-m" / "snapshots" / commit
    snap.parent.mkdir(parents=True)
    shutil.copytree(out, snap)
    calls = []

    def snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, repo_type, revision))
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    model, ckpt = load_jepa_wm(f"hf://org/jepa-agent-m@{commit}")
    assert calls == [("org/jepa-agent-m", "model", commit)]
    assert ckpt.meta == META  # provenance survives the Hub round trip
    from_ckpt, _ = load_jepa_wm(checkpoint)
    assert model.num_hist == from_ckpt.num_hist
    for (name, tensor), (name_ref, tensor_ref) in zip(
        model.state_dict().items(), from_ckpt.state_dict().items(), strict=True
    ):
        assert name == name_ref and torch.equal(tensor, tensor_ref)


def test_load_jepa_wm_refuses_a_replaced_model_safetensors(checkpoint, tmp_path, monkeypatch):
    """An ``hf://`` model path loads under the same check ``fetch`` applies:
    a valid safetensors file with different values — what a Hub UI upload
    that replaced the weights without touching ``config.json`` leaves — is
    refused, not silently loaded."""
    import huggingface_hub

    out = export_weights(checkpoint, tmp_path / "export")
    commit = "b" * 40
    snap = tmp_path / "hub" / "models--org--jepa-agent-m" / "snapshots" / commit
    snap.parent.mkdir(parents=True)
    shutil.copytree(out, snap)
    _perturb(snap / WEIGHTS_FILE)

    def snapshot_download(repo_id, *, repo_type, revision):
        assert repo_type == "model"
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(RuntimeError, match=rf"altered: {WEIGHTS_FILE}"):
        load_jepa_wm(f"hf://org/jepa-agent-m@{commit}")


def _tamper(out: Path, mutate) -> None:
    """Rewrite an export's ``config.json``, weights and sha256 map untouched:
    what a config changed on the Hub (or anywhere else) after its export looks
    like — the map covers the weights, not the config."""
    config = json.loads((out / CONFIG_FILE).read_text())
    mutate(config)
    (out / CONFIG_FILE).write_text(json.dumps(config))


def test_load_jepa_wm_refuses_a_config_that_names_code_outside_the_package(checkpoint, tmp_path):
    """A changed ``config.json`` — weights and their map untouched, so the
    digest check passes — cannot name code for the loader to run:
    ``build_jepa_wm`` instantiates whatever a ``_target_`` resolves to, and
    hydra's own blocklist covers only the few names it knows, so the gate is
    the package boundary, checked before anything is built. ``os.path.expanduser``
    is one hydra does not blocklist; it is refused all the same."""
    out = export_weights(checkpoint, tmp_path / "export")
    for target in ("os.system", "builtins.eval", "subprocess.run", "os.path.expanduser"):
        _tamper(out, lambda config, t=target: config["model"]["encoder"].update(_target_=t))
        with pytest.raises(ValueError, match="inside the jepa_agent package"):
            load_jepa_wm(out)


def test_load_jepa_wm_refuses_an_hf_config_that_names_code(checkpoint, tmp_path, monkeypatch):
    """The same refusal on the ``hf://`` path: the snapshot's digests still
    match, so the model-config check is what refuses the build."""
    import huggingface_hub

    out = export_weights(checkpoint, tmp_path / "export")
    _tamper(out, lambda config: config["model"]["encoder"].update(_target_="os.system"))
    commit = "b" * 40
    snap = tmp_path / "hub" / "models--org--jepa-agent-m" / "snapshots" / commit
    snap.parent.mkdir(parents=True)
    shutil.copytree(out, snap)

    def snapshot_download(repo_id, *, repo_type, revision):
        assert repo_type == "model"
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(ValueError, match="inside the jepa_agent package"):
        load_jepa_wm(f"hf://org/jepa-agent-m@{commit}")


def test_load_jepa_wm_refuses_a_config_with_an_interpolation(checkpoint, tmp_path):
    """No string in the model node may carry a hydra interpolation or resolver:
    the loader would resolve it against its own environment (``${oc.env:HOME}``
    reads the loader's, not the exporter's)."""
    out = export_weights(checkpoint, tmp_path / "export")
    _tamper(out, lambda config: config["model"].update(fusion="${oc.env:HOME}"))
    with pytest.raises(ValueError, match="interpolation"):
        load_jepa_wm(out)


def test_load_jepa_wm_verifies_a_local_export_dir(checkpoint, tmp_path):
    """A local export directory is checked too, when its ``config.json``
    records the map; one from before the map existed — nothing recorded to
    check against — loads as it is."""
    out = export_weights(checkpoint, tmp_path / "export")
    _perturb(out / WEIGHTS_FILE)
    with pytest.raises(RuntimeError, match=rf"altered: {WEIGHTS_FILE}"):
        load_jepa_wm(out)

    config = json.loads((out / CONFIG_FILE).read_text())
    del config["sha256"]  # an export from before the map existed
    (out / CONFIG_FILE).write_text(json.dumps(config))
    model, ckpt = load_jepa_wm(out)
    assert ckpt.meta == META  # provenance survives without the map
    assert model is not None


def _perturb(weights: Path) -> None:
    """Rewrite a safetensors file with one tensor's values shifted: still a
    valid, loadable file, no longer the bytes config.json records."""
    tensors = load_file(weights)
    key = next(iter(tensors))
    tensors[key] = tensors[key] + 1
    save_file(tensors, weights)


def test_cli_exports_a_checkpoint(checkpoint, tmp_path):
    out = tmp_path / "cli"
    assert export_cli([str(checkpoint), str(out)]) == 0
    assert (out / "model.safetensors").is_file() and (out / "config.json").is_file()


def test_load_jepa_wm_reads_a_checkpoint_without_safetensors(checkpoint, monkeypatch):
    """A plain ``.pt`` checkpoint loads in an install without safetensors (it is
    only in the train extra); only export directories need it."""
    import sys

    for name in [m for m in sys.modules if m == "safetensors" or m.startswith("safetensors.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "jepa_agent.models.export", raising=False)
    monkeypatch.setitem(sys.modules, "safetensors", None)  # import now raises
    assert load_jepa_wm(checkpoint) is not None

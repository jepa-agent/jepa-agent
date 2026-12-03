import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

from jepa_agent.models import build_jepa_wm  # noqa: E402
from jepa_agent.models.checkpoint import (  # noqa: E402
    load_checkpoint,
    load_jepa_wm,
    load_model,
    normalize_encoder_config,
    save_checkpoint,
    upgrade_v1_config,
    upgrade_v1_state_dicts,
)

ACTION_DIM, PROPRIO_DIM = 2, 7

# identity vector encoder + no decoder avoids network access (torch.hub / weight downloads)
VECTOR_ENCODER = {"_target_": "training_helpers.SmokeVectorEncoder", "emb_dim": PROPRIO_DIM}
OVERRIDES = [
    "+model=jepa_wm",
    "model/head@model.heads.decoder=none",
    "model/objective=latent",
    "model.image_size=32",
    "+model/loss@model.objective.losses.var=var",
]


@pytest.fixture(scope="module")
def cfg():
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=OVERRIDES)
    with open_dict(cfg):
        cfg.model.encoder = dict(VECTOR_ENCODER)
    return cfg


def test_build_jepa_wm_from_config(cfg):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    assert set(model.heads) == set()
    assert set(model.objective.losses) == {"pred_mse", "var"}
    # vector encoder: single token; broadcast fusion keeps 1 token and widens it
    assert model.encoder.num_tokens == 1
    assert model.encoder.emb_dim == 7 + cfg.model.proprio_emb_dim
    assert model.num_hist == cfg.model.predictor.num_hist


def test_checkpoint_round_trip(cfg, tmp_path):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    optimizers = {"predictor": torch.optim.AdamW(model.predictor.parameters(), lr=1e-3)}
    path = tmp_path / "ckpt" / "model.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        optimizers=optimizers,
        meta={"epoch": 3},
    )

    reloaded, ckpt = load_jepa_wm(path)
    assert ckpt.meta["epoch"] == 3
    assert ckpt.action_dim == ACTION_DIM
    assert ckpt.optim_state_dicts is not None and "predictor" in ckpt.optim_state_dicts
    assert set(ckpt.state_dicts) == {
        "encoder",
        "action_encoder",
        "predictor",
    }  # objective: no params
    for (k1, p1), (k2, p2) in zip(
        model.state_dict().items(), reloaded.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)


def test_checkpoint_carries_the_normalization_statistics(cfg, tmp_path):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    stats = {
        "action_mean": torch.tensor([0.1, -0.2]),
        "action_std": torch.tensor([1.5, 2.0]),
        "state_mean": torch.zeros(PROPRIO_DIM),
        "state_std": torch.ones(PROPRIO_DIM),
        "proprio_mean": torch.full((PROPRIO_DIM,), 0.5),
        "proprio_std": torch.full((PROPRIO_DIM,), 2.5),
    }
    path = tmp_path / "model.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        norm_stats=stats,
    )
    ckpt = load_checkpoint(path)
    assert ckpt.norm_stats is not None
    assert all(torch.equal(ckpt.norm_stats[key], stats[key]) for key in stats)
    # without them (a checkpoint from before they were recorded) the field is None
    save_checkpoint(path, model, config=cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    assert load_checkpoint(path).norm_stats is None


def test_load_checkpoint_rejects_unknown_version(cfg, tmp_path):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, config=cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = 99
    torch.save(payload, path)
    with pytest.raises(ValueError, match="format_version"):
        load_checkpoint(path)


# --- format v1 upgrade --------------------------------------------------------

TOKENIZER = {
    "_target_": "jepa_agent.models.ProprioceptiveEmbedding",
    "num_frames": 1,
    "tubelet_size": 1,
    "use_layernorm": True,
}
V1_CONFIG = {
    "encoder": VECTOR_ENCODER,
    "predictor": {
        "_target_": "jepa_agent.models.predictors.ViTPredictor",
        "depth": 1,
        "heads": 2,
        "mlp_dim": 16,
        "dropout": 0.0,
        "emb_dropout": 0,
    },
    "decoder": {
        "_target_": "jepa_agent.models.decoders.TransposedConvDecoder",
        "observation_shape": [3, 32, 32],
        "depth": 4,
        "kernel_size": 5,
        "stride": 3,
    },
    "action_encoder": TOKENIZER,
    "proprio_encoder": TOKENIZER,
    "conditioning": {
        "_target_": "jepa_agent.models.FeatureConcat",
        "num_proprio_repeat": 1,
        "num_action_repeat": 1,
    },
    "target": {"_target_": "jepa_agent.models.objectives.StopGradTarget"},
    "regularizers": {
        "vicreg": {
            "_target_": "jepa_agent.models.objectives.VICReg",
            "std_coeff": 10.0,
            "cov_coeff": 1.0,
        }
    },
    "image_size": 32,
    "num_hist": 2,
    "num_pred": 1,
    "action_emb_dim": 4,
    "proprio_emb_dim": 3,
    "train_encoder": True,
    "train_predictor": True,
    "train_decoder": False,
}


def _strip(sd, prefix):
    return {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}


def test_v1_checkpoint_upgrades_on_load(tmp_path):
    """A pre-refactor checkpoint rebuilds the same weights under the new layout."""
    new_cfg = OmegaConf.create(upgrade_v1_config(V1_CONFIG))
    reference = build_jepa_wm(new_cfg, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    assert new_cfg.fusion == "broadcast"
    assert set(new_cfg.objective.losses) == {
        "pred_mse",
        "recon_mse",
        "pred_recon_mse",
        "var",
        "covar",
    }
    assert new_cfg.objective.losses.pred_mse.target == "stop-grad"
    assert new_cfg.objective.losses.var.weight == 10.0
    assert new_cfg.heads.decoder._target_ == "jepa_agent.models.TransposedConvDecoder"
    assert new_cfg.heads.decoder.trainable is False
    assert new_cfg.predictor.num_hist == 2 and new_cfg.predictor.fusion == "broadcast"
    assert "num_proprio_repeat" not in new_cfg  # removed; v1 only ever wrote 1

    # the v1 component layout, derived from the reference so weights can be compared
    encoder_sd = reference.encoder.state_dict()
    heads_sd = reference.heads.state_dict()
    v1_state = {
        "encoder": _strip(encoder_sd, "visual."),
        "proprio_encoder": _strip(encoder_sd, "proprio."),
        "action_encoder": reference.action_encoder.state_dict(),
        "predictor": reference.predictor.state_dict(),
        "decoder": {**_strip(heads_sd, "decoder."), "quantize_b.embed": torch.zeros(7, 4)},
    }
    payload = {
        "format_version": 1,
        "jepa_agent_version": "0.0",
        "config_yaml": OmegaConf.to_yaml(OmegaConf.create(V1_CONFIG)),
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "state_dicts": v1_state,
        "optim_state_dicts": None,
        "meta": {"epoch": 7, "frameskip": 5},
    }
    path = tmp_path / "v1.pt"
    torch.save(payload, path)

    model, ckpt = load_jepa_wm(path)
    assert ckpt.meta["epoch"] == 7
    for (k1, p1), (k2, p2) in zip(
        reference.state_dict().items(), model.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)
    assert not any(p.requires_grad for p in model.heads["decoder"].parameters())


def test_v1_aggcos_curvature_becomes_a_pooling_head():
    old = {
        **V1_CONFIG,
        "encoder": {
            "_target_": "jepa_agent.models.encoders.DinoV2Encoder",
            "name": "dinov2_vits14",
            "feature_key": "x_norm_patchtokens",
            "projector": "channel",
            "agg_type": "mlp",
            "agg_mlp_hidden_dim": 512,
            "agg_out_dim": 128,
            "projector_config": {"out_dim": 8, "conv_layers": []},
        },
        "image_size": 224,
        "regularizers": {
            "curvature": {
                "_target_": "jepa_agent.models.objectives.Curvature",
                "mode": "aggcos",
                "weight": 1e-3,
            }
        },
    }
    new = upgrade_v1_config(old)
    assert new["encoder"]["image_size"] == 224
    assert not any(k.startswith("agg") for k in new["encoder"])
    # the pre-split DINO config (string `projector` + `projector_config`) lands on the split class
    assert new["encoder"]["_target_"].endswith("ProjectedDinoV2Encoder")
    assert new["encoder"]["projector"] == {"out_dim": 8, "conv_layers": []}
    assert "projector_config" not in new["encoder"] and "feature_key" not in new["encoder"]
    assert new["heads"]["agg"] == {
        "_target_": "jepa_agent.models.MLPPoolHead",
        "num_tokens": 196,
        "in_dim": 8,
        "out_dim": 128,
        "hidden_dim": 512,
    }
    assert new["objective"]["losses"]["curv"] == {
        "_target_": "jepa_agent.models.objectives.Curv",
        "weight": 1e-3,
        "head": "agg",
    }

    sd = upgrade_v1_state_dicts(
        {
            "encoder": {"base_model.w": torch.zeros(1), "agg_mlp.0.weight": torch.ones(1)},
            "decoder": {"dec.w": torch.zeros(1), "quantize_b.embed": torch.zeros(1)},
        },
        has_agg_head=True,
    )
    assert set(sd["encoder"]) == {"visual.base_model.w"}
    assert set(sd["heads"]) == {"agg.mlp.0.weight", "decoder.dec.w"}
    dropped = upgrade_v1_state_dicts(
        {"encoder": {"agg_mlp.0.weight": torch.ones(1)}}, has_agg_head=False
    )
    assert dropped == {}


def test_v1_proprio_repeat_other_than_one_is_unsupported():
    conditioning = {"_target_": "jepa_agent.models.FeatureConcat", "num_proprio_repeat": 2}
    with pytest.raises(ValueError, match="Cannot upgrade v1 checkpoint: num_proprio_repeat=2"):
        upgrade_v1_config({**V1_CONFIG, "conditioning": conditioning})


def test_v1_decoder_only_is_unsupported():
    with pytest.raises(ValueError, match="predictor"):
        upgrade_v1_config({**V1_CONFIG, "predictor": None})


def test_normalize_encoder_config_handles_every_pre_split_shape():
    plain_old = {
        "_target_": "jepa_agent.models.encoders.DinoV2Encoder",
        "projector": "none",
        "projector_config": None,
        "feature_key": "x_norm_clstoken",
    }
    assert normalize_encoder_config(plain_old) == {
        "_target_": "jepa_agent.models.encoders.DinoV2Encoder",
        "feature_key": "x_norm_clstoken",
    }
    projected_new = {
        "_target_": "jepa_agent.models.encoders.ProjectedDinoV2Encoder",
        "projector": {"_target_": "x"},
    }
    assert normalize_encoder_config(projected_new) == projected_new  # idempotent
    other = {"_target_": "jepa_agent.models.encoders.ResNetSpatial", "dim": 8}
    assert normalize_encoder_config(other) == other


# --- model kinds ---------------------------------------------------------------

TDMPC2_CONFIG = {
    "image_size": 64,
    "latent_dim": 16,
    "mlp_dim": 24,
    "num_bins": 11,
    "num_q": 3,
    "encoder": {
        "_target_": "jepa_agent.models.tdmpc2.TDMPC2Encoder",
        "enc_dim": 24,
        "trunk": {
            "_target_": "jepa_agent.models.tdmpc2.ConvTrunk",
            "image_size": 64,
            "num_channels": 8,
        },
    },
    "predictor": {
        "_target_": "jepa_agent.models.predictors.MLPPredictor",
        "mlp_dim": 24,
        "out_act": {"_target_": "jepa_agent.models.tdmpc2.SimNorm", "dim": 8},
    },
}
TDMPC2_DECODER = {
    "_target_": "jepa_agent.models.TransposedConvDecoder",
    "observation_shape": [3, 64, 64],
    "depth": 4,
}


def test_tdmpc2_checkpoint_roundtrip(tmp_path):
    """The kind registry: a tdmpc2 checkpoint saves per-component state and
    load_model rebuilds it; load_jepa_wm refuses it."""
    from jepa_agent.models.tdmpc2 import TDMPC2, build_tdmpc2

    torch.manual_seed(0)
    cfg = OmegaConf.create(TDMPC2_CONFIG)
    model = build_tdmpc2(cfg, action_dim=4, proprio_dim=2)
    path = tmp_path / "tdmpc2.pt"
    save_checkpoint(path, model, config=cfg, action_dim=4, proprio_dim=2, kind="tdmpc2")

    loaded, ckpt = load_model(path)
    assert ckpt.kind == "tdmpc2"
    assert isinstance(loaded, TDMPC2)
    assert set(ckpt.state_dicts) == {
        "encoder",
        "predictor",
        "reward_head",
        "qs",
        "target_qs",
        "policy",
    }
    for p, q in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(p, q)

    with pytest.raises(ValueError, match="world_model"):
        load_jepa_wm(path)


def test_tdmpc2_checkpoint_carries_optional_decoder(tmp_path):
    """A fitted decoder probe travels as the ``heads`` component and is rebuilt
    from the stored decoder node; checkpoints without one load as before."""
    from jepa_agent.models import TransposedConvDecoder
    from jepa_agent.models.tdmpc2 import TDMPC2, build_tdmpc2

    torch.manual_seed(0)
    cfg = OmegaConf.create({**TDMPC2_CONFIG, "heads": {"decoder": TDMPC2_DECODER}})
    model = build_tdmpc2(cfg, action_dim=4, proprio_dim=2)
    path = tmp_path / "tdmpc2_dec.pt"
    save_checkpoint(path, model, config=cfg, action_dim=4, proprio_dim=2, kind="tdmpc2")
    loaded, ckpt = load_model(path)
    assert set(ckpt.state_dicts["heads"]) == {
        f"decoder.{k}" for k in model.heads["decoder"].state_dict()
    }
    assert isinstance(loaded, TDMPC2) and isinstance(loaded.heads["decoder"], TransposedConvDecoder)
    for p, q in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(p, q)


def test_checkpoint_save_failure_preserves_previous_file(cfg, tmp_path, monkeypatch):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    path = tmp_path / "model_latest.pt"

    def save(epoch):
        save_checkpoint(
            path,
            model,
            config=cfg.model,
            action_dim=ACTION_DIM,
            proprio_dim=PROPRIO_DIM,
            meta={"epoch": epoch},
        )

    save(1)
    original_save = torch.save

    def interrupted_save(payload, target):
        with open(target, "wb") as f:
            f.write(b"truncated")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="interrupted write"):
        save(2)
    assert load_checkpoint(path).meta["epoch"] == 1
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(torch, "save", original_save)
    save(2)
    assert load_checkpoint(path).meta["epoch"] == 2
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoint_save_replaces_stale_temp_file(cfg, tmp_path):
    model = build_jepa_wm(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    path = tmp_path / "model_latest.pt"
    temp_path = tmp_path / ".model_latest.pt.tmp"
    temp_path.write_bytes(b"interrupted save" * 100000)

    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        meta={"epoch": 2},
    )

    assert load_checkpoint(path).meta["epoch"] == 2
    assert list(tmp_path.iterdir()) == [path]

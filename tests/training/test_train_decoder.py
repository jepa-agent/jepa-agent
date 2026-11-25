"""Decoder probe: fits a decoder head on a frozen checkpoint of either family and
writes a checkpoint that decodes while planning exactly as before."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")

from omegaconf import OmegaConf, open_dict  # noqa: E402
from training_helpers import smoke_train_cfg  # noqa: E402

from jepa_agent.data.stats import STATS_KEYS  # noqa: E402
from jepa_agent.models import build_jepa_wm  # noqa: E402
from jepa_agent.models.checkpoint import load_jepa_wm, load_model, save_checkpoint  # noqa: E402
from jepa_agent.models.heads import ViewsDecoder  # noqa: E402
from jepa_agent.models.tdmpc2 import TDMPC2, build_tdmpc2  # noqa: E402
from jepa_agent.training.train_decoder import DecoderProbeTrainer  # noqa: E402

TDMPC2_CFG = {
    "image_size": 64,
    "latent_dim": 16,
    "mlp_dim": 24,
    "num_bins": 11,
    "vmin": -5.0,
    "vmax": 5.0,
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


def make_cfg(ckpt_path, dataset, decoder, **training):
    losses = {
        "recon_mse": {
            "_target_": "jepa_agent.models.objectives.ReconMSE",
            "head": "decoder",
            "source": "z",
            "weight": 1.0,
        },
        "pred_recon_mse": {
            "_target_": "jepa_agent.models.objectives.ReconMSE",
            "head": "decoder",
            "source": "z_pred",
            "weight": training.pop("pred_weight", 0.0),
        },
    }
    return OmegaConf.create(
        {
            "ckpt_path": str(ckpt_path),
            "frameskip": None,
            "env": {"name": "dummy"},
            "wandb": {"mode": "disabled"},
            "dataset": {"_target_": f"training_helpers.{dataset}", "n_traj": 2, "traj_len": 8},
            "decoder": decoder,
            "objective": {"_target_": "jepa_agent.models.objectives.Objective", "losses": losses},
            "training": {
                "seed": 0,
                "batch_size": 4,
                "epochs": 1,
                "save_every_x_epoch": 1,
                "num_workers": 0,
                "lr": 1e-3,
                "horizon": 1,
                **training,
            },
        }
    )


@pytest.fixture
def tdmpc2_ckpt(tmp_path):
    torch.manual_seed(0)
    cfg = OmegaConf.create(TDMPC2_CFG)
    model = build_tdmpc2(cfg, action_dim=4, proprio_dim=2)
    path = tmp_path / "base" / "model_5.pt"
    save_checkpoint(
        path,
        model,
        config=cfg,
        action_dim=4,
        proprio_dim=2,
        meta={"epoch": 5, "frameskip": 2},
        kind="tdmpc2",
    )
    return path


@pytest.fixture
def jepa_ckpt(tmp_path):
    torch.manual_seed(0)
    cfg = smoke_train_cfg("model/head@model.heads.decoder=none", "model/objective=latent")
    model = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    path = tmp_path / "base" / "model_3.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=2,
        proprio_dim=2,
        meta={"epoch": 3, "frameskip": 1},
    )
    return path


TCONV = {
    "_target_": "jepa_agent.models.TransposedConvDecoder",
    "observation_shape": [3, 64, 64],
    "depth": 4,
}
SMOKE_DECODER = {"_target_": "training_helpers.SmokeDecoder"}


def test_probe_fits_a_tdmpc2_checkpoint(tmp_path, tdmpc2_ckpt, monkeypatch):
    """Only the head moves; frameskip comes from the base checkpoint; the output
    reloads as a TDMPC2 whose decoder is an inference-only head."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    trainer = DecoderProbeTrainer(make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV))
    assert trainer.frameskip == 2 and trainer.kind == "tdmpc2"
    frozen = [p for n, p in trainer.model.named_parameters() if not n.startswith("heads.")]
    frozen_before = [p.detach().clone() for p in frozen]
    head_before = [p.detach().clone() for p in trainer.head.parameters()]

    trainer.run()

    assert all(torch.equal(p, b) for p, b in zip(frozen, frozen_before, strict=True))
    assert any(
        not torch.equal(p, b) for p, b in zip(trainer.head.parameters(), head_before, strict=True)
    )
    model, ckpt = load_model(run_dir / "checkpoints" / "model_latest.pt")
    assert isinstance(model, TDMPC2)
    assert ckpt.kind == "tdmpc2" and ckpt.meta["frameskip"] == 2
    assert ckpt.meta["base_ckpt"] == str(tdmpc2_ckpt)
    assert ckpt.meta["probe_weights"] == {"recon_mse": 1.0, "pred_recon_mse": 0.0}
    assert ckpt.config.heads.decoder._target_.endswith("TransposedConvDecoder")
    assert ckpt.config.heads.decoder.trainable is False
    assert "heads" in ckpt.state_dicts
    assert set(ckpt.optim_state_dicts or {}) == {"decoder"}
    obs = {"visual": torch.rand(1, 1, 3, 64, 64), "proprio": torch.randn(1, 1, 2)}
    z = model.eval().rollout(obs, torch.randn(1, 3, 4))
    assert model.decode(z).shape == (1, 4, 3, 64, 64)


def test_probe_fits_a_jepa_checkpoint_on_predictions_too(tmp_path, jepa_ckpt, monkeypatch):
    """The same probe on a JEPA world model, also training on its two-step
    rollout: the stored head passes the wiring check (inference-only) and the
    rebuilt model decodes rollouts."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    cfg = make_cfg(jepa_ckpt, "load_synthetic_dataset", SMOKE_DECODER, horizon=2, pred_weight=0.5)
    trainer = DecoderProbeTrainer(cfg)
    assert trainer.num_hist == 2 and trainer.kind == "world_model"
    trainer.run()
    assert trainer.metrics.means() == {}  # flushed per epoch

    model, ckpt = load_jepa_wm(run_dir / "checkpoints" / "model_latest.pt")
    assert "decoder" in model.heads and not any(
        p.requires_grad for p in model.heads["decoder"].parameters()
    )
    assert ckpt.meta["probe_horizon"] == 2
    assert ckpt.meta["probe_weights"]["pred_recon_mse"] == 0.5
    obs = {"visual": torch.rand(1, 2, 3, 32, 32), "proprio": torch.randn(1, 2, 2)}
    z = model.eval().rollout(obs, torch.randn(1, 3, 2))
    assert model.decode(z).shape == (1, 4, 3, 32, 32)


def test_probe_decodes_each_view_of_a_two_view_checkpoint(tmp_path, monkeypatch):
    """A decoder probed on side + wrist views decodes each view: the head is wrapped
    in ViewsDecoder when fitted and again when the probe checkpoint reloads, under the
    same keys, and the validation plot lays the views side by side."""
    torch.manual_seed(0)
    cfg = smoke_train_cfg("model/head@model.heads.decoder=none", "model/objective=latent")
    with open_dict(cfg):
        cfg.model.encoder = {
            "_target_": "jepa_agent.models.encoders.ConcatEncoder",
            "channels": {"side": 3, "wrist": 3},
            "encoder": {"_target_": "training_helpers.SmokeEncoder"},
        }
    base = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    ckpt_path = tmp_path / "base" / "model_3.pt"
    save_checkpoint(
        ckpt_path, base, config=cfg.model, action_dim=2, proprio_dim=2, meta={"frameskip": 1}
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    probe_cfg = make_cfg(ckpt_path, "load_synthetic_dataset", SMOKE_DECODER)
    probe_cfg.dataset.channels = 6
    trainer = DecoderProbeTrainer(probe_cfg)
    assert isinstance(trainer.head, ViewsDecoder) and trainer.head.views == 2
    trainer.run()
    assert (run_dir / "valid" / "valid_e00001.png").exists()

    model, ckpt = load_jepa_wm(run_dir / "checkpoints" / "model_latest.pt")
    assert isinstance(model.heads["decoder"], ViewsDecoder)
    assert set(ckpt.state_dicts["heads"]) == {
        "decoder.decoder.linear.weight",
        "decoder.decoder.linear.bias",
    }
    obs = {"visual": torch.rand(1, 2, 6, 32, 32), "proprio": torch.randn(1, 2, 2)}
    z = model.eval().rollout(obs, torch.randn(1, 3, 2))
    assert model.decode(z).shape == (1, 4, 6, 32, 32)


def test_probe_resumes_to_the_total_budget(tmp_path, tdmpc2_ckpt, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    DecoderProbeTrainer(make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV)).run()
    resumed = DecoderProbeTrainer(
        make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV, epochs=2)
    )
    assert resumed.epoch == 1
    resumed.run()
    assert resumed.epoch == 2
    assert (run_dir / "checkpoints" / "model_2.pt").exists()


def test_probe_checkpoints_carry_statistics_and_a_legacy_probe_falls_back_to_the_base(
    tmp_path, tdmpc2_ckpt, monkeypatch
):
    """The probe records the dataset's statistics; resuming prefers its own
    checkpoint's and falls back to the base checkpoint's when the probe's
    checkpoint predates them."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    DecoderProbeTrainer(make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV)).run()
    probe = load_model("checkpoints/model_latest.pt")[1]
    assert probe.norm_stats is not None and set(probe.norm_stats) == set(STATS_KEYS)
    payload = torch.load("checkpoints/model_latest.pt", weights_only=True)
    payload["norm_stats"] = None  # a probe checkpoint from before they were recorded
    torch.save(payload, "checkpoints/model_latest.pt")
    base_stats = load_model(tdmpc2_ckpt)[1].norm_stats
    resumed = DecoderProbeTrainer(
        make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV, epochs=2)
    )
    assert resumed.epoch == 1
    slicer: Any = resumed.dataloaders["train"].dataset
    received = slicer.dataset.norm_stats_received
    if base_stats is None:
        assert received is None  # the base predates them too: nothing to hand over
    else:
        assert all(torch.equal(received[key], base_stats[key]) for key in STATS_KEYS)


def test_probe_rejects_terms_on_other_heads(tmp_path, tdmpc2_ckpt, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV)
    cfg.objective.losses.recon_mse.head = "agg"
    with pytest.raises(ValueError, match="fits 'decoder' only"):
        DecoderProbeTrainer(cfg)


def test_probe_drop_last_drops_the_short_train_batch(tmp_path, tdmpc2_ckpt, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(tdmpc2_ckpt, "load_synthetic_dataset64", TCONV, batch_size=3)
    kept = DecoderProbeTrainer(cfg).dataloaders
    cfg.training.drop_last = True
    dropped = DecoderProbeTrainer(cfg).dataloaders
    n = sum(len(batch[1]) for batch in kept["train"])  # windows in the train split
    assert n % 3 != 0  # the fixture has a short last batch to drop
    assert (len(kept["train"]), len(dropped["train"])) == (n // 3 + 1, n // 3)
    assert len(dropped["valid"]) == len(kept["valid"])
    cfg.training.batch_size = n + 1
    with pytest.raises(ValueError, match="drop_last needs at least one full batch"):
        DecoderProbeTrainer(cfg)

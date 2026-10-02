import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("torchvision")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from jepa_agent.models.checkpoint import load_jepa_wm  # noqa: E402
from jepa_agent.models.export import export_weights  # noqa: E402
from jepa_agent.training import Trainer  # noqa: E402

SMOKE_OVERRIDES = [
    "model.image_size=32",
    "model.predictor.num_hist=2",
    "model.predictor.num_pred=1",
    "model.action_emb_dim=4",
    "model.proprio_emb_dim=3",
    "model.predictor.depth=1",
    "model.predictor.heads=2",
    "model.predictor.mlp_dim=16",
    "frameskip=1",
    "training.epochs=1",
    "training.batch_size=4",
    "training.num_workers=0",
    "training.mixed_precision=no",
    "training.save_every_x_iterations=0",
]
NO_DECODER = ["model/head@model.heads.decoder=none", "model/objective=latent"]


def make_cfg(extra_overrides=(), decoder=False):
    overrides = [*SMOKE_OVERRIDES, *([] if decoder else NO_DECODER), *extra_overrides]
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
        if decoder:
            trainable = bool(cfg.model.heads.decoder.get("trainable", True))
            cfg.model.heads.decoder = {
                "_target_": "training_helpers.SmokeDecoder",
                "trainable": trainable,
            }
        cfg.dataset = {"_target_": "training_helpers.load_synthetic_dataset"}
    return cfg


def test_trainer_smoke_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg())
    assert trainer.epoch == 0
    trainer.run()

    ckpt_path = Path("checkpoints/model_1.pt")
    assert ckpt_path.exists() and Path("checkpoints/model_latest.pt").exists()
    metrics = [json.loads(line) for line in Path("metrics.train.jsonl").read_text().splitlines()]
    assert metrics[-1]["epoch"] == 1
    assert "train_loss" in metrics[-1] and "val_loss" in metrics[-1]

    model, ckpt = load_jepa_wm(ckpt_path)
    assert ckpt.meta["epoch"] == 1
    assert ckpt.meta["frameskip"] == 1
    assert ckpt.action_dim == 2 and ckpt.proprio_dim == 2
    assert ckpt.optim_state_dicts is not None
    assert set(ckpt.optim_state_dicts) == {
        "encoder",
        "proprio_encoder",
        "action_encoder",
        "predictor",
    }
    assert "decoder" not in model.heads

    # epoch metrics were flushed (accumulator empty between epochs)
    assert trainer.metrics.means() == {}

    # resume: a fresh Trainer picks up model_latest.pt; training.epochs is the
    # TOTAL budget, so epochs=2 trains exactly the missing epoch 2
    resumed = Trainer(make_cfg(["training.epochs=2"]))
    assert resumed.epoch == 1
    resumed.run()
    assert Path("checkpoints/model_2.pt").exists()

    # a completed budget resumes to a no-op instead of training more
    completed = Trainer(make_cfg(["training.epochs=2"]))
    assert completed.epoch == 2
    completed.run()
    assert not Path("checkpoints/model_3.pt").exists()


def test_mid_epoch_logging_includes_val_probe(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    trainer = Trainer(
        make_cfg(["training.log_every_x_iterations=2", "training.val_batches_per_log=1"])
    )
    records = []
    trainer.wandb_run = SimpleNamespace(log=lambda d, **k: records.append(d))
    trainer.run()

    mid_epoch = [r for r in records if "global_step" in r]
    assert mid_epoch, "expected mid-epoch flushes"
    assert all("train_loss" in r and "val_loss" in r for r in mid_epoch)
    assert all("train_pred_mse" in r for r in mid_epoch)


def test_trainer_decoder_epoch_gating(tmp_path, monkeypatch):
    """With decoder_start_epoch beyond the run, the decoder never trains and its
    terms never enter the loss, but its optimizer state is still checkpointed."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.decoder_start_epoch=5"], decoder=True))
    decoder_before = [p.detach().clone() for p in trainer.wm.heads["decoder"].parameters()]
    trainer.run()

    assert not trainer.decoder_active()
    assert all(
        torch.equal(p, b)
        for p, b in zip(trainer.wm.heads["decoder"].parameters(), decoder_before, strict=True)
    )
    assert not trainer.wm.objective.losses["recon_mse"].enabled
    _model, ckpt = load_jepa_wm("checkpoints/model_1.pt")
    assert ckpt.optim_state_dicts is not None and "decoder" in ckpt.optim_state_dicts
    assert "heads" in ckpt.state_dicts


def test_trainer_with_decoder_trains_it_and_plots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(decoder=True))
    decoder_before = [p.detach().clone() for p in trainer.wm.heads["decoder"].parameters()]
    trainer.run()
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.wm.heads["decoder"].parameters(), decoder_before, strict=True)
    )
    assert list(Path("train").glob("*.png")) and list(Path("rollout_plots").glob("*.png"))


def test_trainer_export_weights_flag(tmp_path, monkeypatch):
    """training.export_weights: off by default; when set, the run's end writes
    export/ — identical to exporting the final checkpoint standalone."""
    monkeypatch.chdir(tmp_path)
    Trainer(make_cfg()).run()  # the flag defaults to false
    assert not Path("export").exists()

    Trainer(make_cfg(["training.epochs=2", "training.export_weights=true"])).run()
    export = Path("export")
    assert (export / "model.safetensors").is_file() and (export / "config.json").is_file()

    export_weights("checkpoints/model_latest.pt", tmp_path / "standalone")
    for name in ("model.safetensors", "config.json"):
        assert (export / name).read_bytes() == (tmp_path / "standalone" / name).read_bytes()

    _model, ckpt = load_jepa_wm(export)
    assert ckpt.meta["epoch"] == 2
    assert "git_commit" in ckpt.meta  # this test runs from a checkout
    assert "dataset" not in ckpt.meta  # the synthetic loader has no data_path


def test_trainer_steps_change_trainable_params(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg())
    pred_before = [p.detach().clone() for p in trainer.wm.predictor.parameters()]
    enc_before = [p.detach().clone() for p in trainer.wm.encoder.parameters()]
    trainer.run()
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.wm.predictor.parameters(), pred_before, strict=True)
    )
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.wm.encoder.parameters(), enc_before, strict=True)
    )


def test_decoder_terms_follow_the_schedule_not_the_trainable_flag(tmp_path, monkeypatch):
    """A frozen decoder keeps its terms (an attached term trains the representation
    through it); before decoder_start_epoch the terms are off for any decoder."""
    monkeypatch.chdir(tmp_path)
    frozen = Trainer(
        make_cfg(
            [
                "model.heads.decoder.trainable=false",
                "model.objective.losses.recon_mse.detach=false",
            ],
            decoder=True,
        )
    )
    assert "decoder" not in frozen.optimizers  # nothing to step
    frozen.run()  # one epoch, decoder_start_epoch=1
    assert frozen.decoder_active()
    assert frozen.wm.objective.term("recon_mse").enabled
    assert "decoder" not in frozen._active_optimizers(frozen.decoder_active())
    assert Path("checkpoints/model_1.pt").exists()

    (tmp_path / "later").mkdir()
    monkeypatch.chdir(tmp_path / "later")
    later = Trainer(make_cfg(["training.decoder_start_epoch=2"], decoder=True))
    later.epoch = 1
    later._gate_decoder_terms(later.decoder_active())
    assert not later.wm.objective.term("recon_mse").enabled
    later.epoch = 2
    later._gate_decoder_terms(later.decoder_active())
    assert later.wm.objective.term("recon_mse").enabled
    assert "decoder" in later._active_optimizers(later.decoder_active())


def test_frozen_components_get_no_optimizer(tmp_path, monkeypatch):
    """requires_grad decides: a frozen predictor has no optimizer and its weights hold."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["model.train_predictor=false"]))
    assert set(trainer.optimizers) == {"encoder", "proprio_encoder", "action_encoder"}
    before = [p.detach().clone() for p in trainer.wm.predictor.parameters()]
    trainer.run()
    assert all(
        torch.equal(p, b) for p, b in zip(trainer.wm.predictor.parameters(), before, strict=True)
    )

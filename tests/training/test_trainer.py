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
from jepa_agent.training import Trainer  # noqa: E402

SMOKE_OVERRIDES = [
    "model/decoder=none",
    "model.image_size=32",
    "model.num_hist=2",
    "model.num_pred=1",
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


def make_cfg(extra_overrides=()):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[*SMOKE_OVERRIDES, *extra_overrides])
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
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
    assert set(ckpt.optim_state_dicts) == {"encoder", "predictor", "action_proprio"}
    assert model.predictor is not None and model.decoder is None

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


def test_trainer_decoder_epoch_gating(tmp_path, monkeypatch):
    """With decoder_start_epoch beyond the run, the decoder never trains but
    its optimizer state is still checkpointed."""
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(["training.decoder_start_epoch=5"])
    with open_dict(cfg):
        cfg.model.decoder = {"_target_": "training_helpers.SmokeDecoder"}
    trainer = Trainer(cfg)
    decoder_before = [p.detach().clone() for p in trainer.wm.decoder.parameters()]
    trainer.run()

    assert not trainer.decoder_training_active()
    assert all(
        torch.equal(p, b)
        for p, b in zip(trainer.wm.decoder.parameters(), decoder_before, strict=True)
    )
    _model, ckpt = load_jepa_wm("checkpoints/model_1.pt")
    assert ckpt.optim_state_dicts is not None and "decoder" in ckpt.optim_state_dicts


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

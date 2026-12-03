import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("torchvision")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from jepa_agent.data.stats import STATS_KEYS  # noqa: E402
from jepa_agent.models.checkpoint import load_checkpoint, load_jepa_wm  # noqa: E402
from jepa_agent.models.export import export_weights  # noqa: E402
from jepa_agent.training import Trainer  # noqa: E402
from jepa_agent.training.train_jepa_wm import (  # noqa: E402
    EpochPermutationBatchSampler,
    _git_commit,
    warmup_cosine_factor,
)

SMOKE_OVERRIDES = [
    # a real composed model: the export a run writes must load, and load only
    # builds classes inside the jepa_agent package, so the encoder is the
    # from-scratch resnet_spatial — no torch.hub, no pretrained download
    "model/encoder=resnet_spatial",
    "model.encoder.dim=8",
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
        if decoder:
            # the decoder stays the 32px stub (the real one reconstructs 224px
            # frames); decoder runs load from checkpoints, never from exports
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


def test_checkpoint_carries_the_training_splits_statistics_and_resume_reads_them(
    tmp_path, monkeypatch
):
    """The trainer records the train dataset's six statistics in every
    checkpoint; a resumed run hands them to the loader instead of recomputing."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg())
    assert trainer.train_traj_dset.norm_stats_received is None
    trainer.run()
    ckpt = load_checkpoint("checkpoints/model_latest.pt")
    assert ckpt.norm_stats is not None
    for key in STATS_KEYS:
        assert torch.equal(ckpt.norm_stats[key], getattr(trainer.train_traj_dset, key))
    resumed = Trainer(make_cfg(["training.epochs=2"]))
    received = resumed.train_traj_dset.norm_stats_received
    assert received is not None
    assert all(torch.equal(received[key], ckpt.norm_stats[key]) for key in STATS_KEYS)


def test_resuming_a_legacy_checkpoint_on_a_normalized_dataset_needs_its_rule(tmp_path, monkeypatch):
    """A checkpoint that recorded no statistics cannot be resumed under a guessed
    rule: the run names it with +dataset.stats_from, else refuses."""
    monkeypatch.chdir(tmp_path)
    Trainer(make_cfg()).run()
    payload = torch.load("checkpoints/model_latest.pt", weights_only=True)
    payload["norm_stats"] = None  # as a checkpoint from before they were recorded
    torch.save(payload, "checkpoints/model_latest.pt")

    def cfg_with(**dataset):
        cfg = make_cfg(["training.epochs=2"])
        with open_dict(cfg):
            cfg.dataset.update(dataset)
        return cfg

    with pytest.raises(ValueError, match=r"\+dataset.stats_from"):
        Trainer(cfg_with(normalize_action=True))
    Trainer(cfg_with())  # a raw dataset needs no rule
    Trainer(cfg_with(normalize_action=True, stats_from="train"))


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


def test_trainer_export_weights_saves_the_final_state_first(tmp_path, monkeypatch):
    """A save cadence that misses the last epoch still exports the finished
    model: the final state is checkpointed before the export."""
    monkeypatch.chdir(tmp_path)
    # 3 epochs saved every 2 — without saving first, the export would be epoch 2
    Trainer(
        make_cfg(
            ["training.epochs=3", "training.save_every_x_epoch=2", "training.export_weights=true"]
        )
    ).run()
    assert Path("checkpoints/model_3.pt").is_file()
    _model, ckpt = load_jepa_wm(Path("export"))
    assert ckpt.meta["epoch"] == 3

    # no checkpoint at all before the end: still the finished model
    (tmp_path / "fresh").mkdir()
    monkeypatch.chdir(tmp_path / "fresh")
    Trainer(
        make_cfg(
            ["training.epochs=2", "training.save_every_x_epoch=5", "training.export_weights=true"]
        )
    ).run()
    assert Path("checkpoints/model_2.pt").is_file()
    _model, ckpt = load_jepa_wm(Path("export"))
    assert ckpt.meta["epoch"] == 2


def test_trainer_export_weights_after_an_intra_epoch_checkpoint(tmp_path, monkeypatch):
    """Steps taken after an intra-epoch checkpoint are not in it; the export is
    the finished model, not that checkpoint."""
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(
        [
            "training.epochs=1",
            "training.save_every_x_epoch=5",  # no epoch-end save
            "training.save_every_x_iterations=2",  # a checkpoint mid-epoch
            "training.export_weights=true",
        ]
    )
    with open_dict(cfg):
        cfg.dataset.n_traj = 16  # 4 iterations per epoch; the checkpoint lands at i=2
    trainer = Trainer(cfg)
    trainer.run()

    model, _ckpt = load_jepa_wm(Path("export"))
    final, exported = trainer.wm.state_dict(), model.state_dict()  # device differs on GPU hosts
    assert set(final) == set(exported)
    assert all(torch.equal(final[key].cpu(), exported[key]) for key in final)


def test_a_failed_run_exports_nothing(tmp_path, monkeypatch):
    """The export is end-of-success only: an exception in the epoch loop skips it."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.epochs=2", "training.export_weights=true"]))

    def explode():
        raise RuntimeError("training failed")

    monkeypatch.setattr(trainer, "train_epoch", explode)
    with pytest.raises(RuntimeError, match="training failed"):
        trainer.run()
    assert not Path("export").exists()


def test_trainer_records_the_commit_of_the_hub_data_it_trained_on(tmp_path, monkeypatch):
    """An hf:// data_path: the loaders read the snapshot it resolves to (once,
    up front), and the checkpoint records that snapshot's commit, not just the
    requested tag."""
    monkeypatch.chdir(tmp_path)
    import huggingface_hub

    snapshot = tmp_path / "cache" / "datasets--org--coll" / "snapshots" / "deadbeef"
    calls = []

    def fake_snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, repo_type, revision))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    cfg = make_cfg(["training.epochs=1"])
    with open_dict(cfg):
        cfg.dataset.data_path = "hf://org/coll@v1"
    trainer = Trainer(cfg)

    # the tag is pinned to its commit, then that commit is read (not once per loader)
    assert calls == [("org/coll", "dataset", "v1"), ("org/coll", "dataset", "deadbeef")]
    assert str(trainer.train_traj_dset.data_path) == str(snapshot)  # loaders read the snapshot
    trainer.run()

    provenance = {
        "path": "hf://org/coll@v1",
        "repo": "org/coll",
        "revision": "v1",
        "commit": "deadbeef",
    }
    assert trainer.dataset_prov == provenance
    assert load_checkpoint("checkpoints/model_latest.pt").meta["dataset"] == provenance


def test_git_commit_names_the_checkout_only_when_the_import_is_its_source(tmp_path, monkeypatch):
    """A wheel installed in <repo>/.venv lets git walk up to the enclosing repo;
    the commit recorded is then none, not that repo's."""
    import subprocess

    import jepa_agent

    repo = tmp_path / "repo"
    (repo / "src" / "jepa_agent").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "x"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()

    monkeypatch.setattr(jepa_agent, "__file__", str(repo / "src" / "jepa_agent" / "__init__.py"))
    assert _git_commit() == head  # a source-layout import names its checkout

    wheel = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "jepa_agent" / "__init__.py"
    wheel.parent.mkdir(parents=True)  # git -C needs a real directory to walk up from
    monkeypatch.setattr(jepa_agent, "__file__", str(wheel))
    assert _git_commit() is None  # a wheel inside the repo is not the repo's code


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


# --- grad clipping, weight decay, and the LR schedule ------------------------------


def test_warmup_cosine_factor_matches_the_reference_schedule():
    """stable-pretraining's LinearWarmupCosineAnnealingLR: linear warmup, then cosine."""
    factor = lambda c: warmup_cosine_factor(c, warmup_steps=10, max_steps=100)
    assert factor(0) == 0.0
    assert factor(5) == 0.5
    assert factor(9) == 0.9
    assert factor(10) == pytest.approx(1.0)
    assert factor(55) == pytest.approx(0.5)  # the cosine's midpoint
    assert factor(99) == pytest.approx(0.5 * (1 + math.cos(math.pi * 89 / 90)))


def make_schedule_cfg(overrides=(), *, warmup_fraction=0.5):
    cfg = make_cfg([*overrides, "training.batch_size=2", "training.epochs=2"])
    with open_dict(cfg):
        # the synthetic train set holds 40 windows, so batch 2 gives 20
        # steps/epoch: 2 epochs x 20 steps, warmup_fraction 0.5 -> 20 warmup steps
        cfg.training.lr_schedule = {"type": "warmup_cosine", "warmup_fraction": warmup_fraction}
    return cfg


def test_lr_schedule_advances_per_optimizer_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_schedule_cfg())
    base = trainer.base_lrs["predictor"]
    # (epoch, step) -> the lr factor at global steps 0, 1, 20, 21
    expected = [
        (1, 0, 0.0),
        (1, 1, 0.05),
        (2, 0, 1.0),
        (2, 1, 0.5 * (1 + math.cos(math.pi / 20))),
    ]
    for epoch, step, factor in expected:
        trainer._apply_lr(epoch, step)
        assert trainer.optimizers["predictor"].param_groups[0]["lr"] == pytest.approx(base * factor)


def test_lr_schedule_resume_keeps_the_configured_base_lr(tmp_path, monkeypatch):
    """The checkpoint's optimizer state holds the last scheduled lr; a resumed run
    must still scale the configured lr, not that one."""
    monkeypatch.chdir(tmp_path)
    Trainer(make_schedule_cfg()).run()  # ends near lr 0, the cosine's end
    resumed = Trainer(make_schedule_cfg())
    assert resumed.epoch == 2
    configured = float(resumed.cfg.training.optimizers.predictor.lr)
    assert resumed.base_lrs["predictor"] == pytest.approx(configured)


def test_grad_clip_bounds_the_norm(tmp_path, monkeypatch):
    """training.grad_clip caps the global grad norm; the logged value is the pre-clip one."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.grad_clip=1e-8"]))
    obs, act, _state = next(iter(trainer.dataloaders["train"]))
    loss = trainer.model(obs, act).loss
    pre_clip = trainer._step_optimizers(loss, trainer.decoder_active())
    assert pre_clip is not None and pre_clip.item() > 1e-8  # the clip bit
    grads = [p.grad.cpu().double() for p in trainer.model.parameters() if p.grad is not None]
    clipped = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    assert clipped.item() == pytest.approx(1e-8, rel=1e-3)


def test_optimizer_weight_decay_reaches_the_optimizer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg()
    with open_dict(cfg):
        cfg.training.optimizers.predictor.weight_decay = 1e-3
    trainer = Trainer(cfg)
    groups = {name: opt.param_groups[0] for name, opt in trainer.optimizers.items()}
    assert groups["predictor"]["weight_decay"] == pytest.approx(1e-3)


def test_warmup_cosine_final_fraction():
    factor = lambda c: warmup_cosine_factor(c, warmup_steps=10, max_steps=100, final_fraction=0.1)
    assert factor(0) == 0.0  # warmup is unchanged
    assert factor(5) == 0.5
    assert factor(9) == 0.9
    assert factor(10) == pytest.approx(1.0)
    assert factor(55) == pytest.approx((1.0 + 0.1) / 2)  # midpoint between 1 and floor
    assert factor(100) == pytest.approx(0.1)  # floor at the horizon
    # final_fraction=0 is bit-identical to the reference expression
    for c in (0, 5, 9, 10, 33, 55, 77, 99, 100):
        ref = c / 10 if c < 10 else 0.5 * (1 + math.cos(math.pi * (c - 10) / 90))
        assert warmup_cosine_factor(c, warmup_steps=10, max_steps=100) == ref
        assert warmup_cosine_factor(c, warmup_steps=10, max_steps=100, final_fraction=0.0) == ref


def test_lr_schedule_final_fraction_reaches_the_optimizer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg()
    with open_dict(cfg):
        cfg.training.lr_schedule.final_fraction = 0.1
    trainer = Trainer(cfg)
    base = trainer.base_lrs["predictor"]
    trainer._apply_lr(2, 10)  # global step 30: halfway through the 20-step cosine
    assert trainer.optimizers["predictor"].param_groups[0]["lr"] == pytest.approx(base * 0.55)
    # the last update training runs (global step 39) sits just above the floor
    trainer._apply_lr(2, 19)
    last = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 19 / 20))
    assert trainer.optimizers["predictor"].param_groups[0]["lr"] == pytest.approx(base * last)
    assert base * 0.1 < trainer.optimizers["predictor"].param_groups[0]["lr"] < base * 0.11
    trainer._apply_lr(3, 0)  # global step 40: horizon (never trained), exactly the floor
    assert trainer.optimizers["predictor"].param_groups[0]["lr"] == pytest.approx(base * 0.1)


@pytest.mark.parametrize(
    "value", [-0.1, 1.5, True, False, None, "0.1", float("nan"), float("inf"), float("-inf")]
)
def test_lr_schedule_final_fraction_rejects_invalid_values(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg()
    with open_dict(cfg):
        cfg.training.lr_schedule.final_fraction = value
    with pytest.raises(ValueError, match=r"training\.lr_schedule\.final_fraction"):
        Trainer(cfg)


@pytest.mark.parametrize("value", [0, 1, 1.0])
def test_lr_schedule_final_fraction_accepts_the_endpoints(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg()
    with open_dict(cfg):
        cfg.training.lr_schedule.final_fraction = value
    assert Trainer(cfg).final_lr_fraction == float(value)


def test_checkpoint_records_lr_schedule_and_resume_guards_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg(["training.max_steps=30"])
    with open_dict(cfg):
        cfg.training.lr_schedule.final_fraction = 0.1
    Trainer(cfg).run()
    meta = load_checkpoint("checkpoints/model_latest.pt").meta
    assert meta["lr_schedule"] == {
        "type": "warmup_cosine",
        "steps_per_epoch": 20,
        "warmup_steps": 15,
        "total_optimizer_steps": 30,
        "final_fraction": 0.1,
    }
    assert Trainer(cfg).global_step == 30  # same schedule resumes
    # a changed batch size keeps horizon and warmup (max_steps caps both) but moves the
    # step counter rebuilt from (epoch, step-in-epoch): it raises
    smaller_batch = make_cfg(
        ["training.batch_size=1", "training.epochs=2", "training.max_steps=30"]
    )
    with open_dict(smaller_batch):
        smaller_batch.training.lr_schedule = {
            "type": "warmup_cosine",
            "warmup_fraction": 0.5,
            "final_fraction": 0.1,
        }
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(smaller_batch)

    # changed warmup length raises
    changed_warmup = make_schedule_cfg(["training.max_steps=30"], warmup_fraction=0.25)
    with open_dict(changed_warmup):
        changed_warmup.training.lr_schedule.final_fraction = 0.1
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(changed_warmup)

    # changed horizon (max_steps) raises
    changed_horizon = make_schedule_cfg(["training.max_steps=40"])
    with open_dict(changed_horizon):
        changed_horizon.training.lr_schedule.final_fraction = 0.1
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(changed_horizon)

    # changed floor raises
    changed_floor = make_schedule_cfg(["training.max_steps=30"])
    with open_dict(changed_floor):
        changed_floor.training.lr_schedule.final_fraction = 0.2
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(changed_floor)

    # dropping the schedule on resume raises
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(make_cfg(["training.batch_size=2", "training.epochs=2", "training.max_steps=30"]))

    # a checkpoint without a schedule records None and refuses one added on resume
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    plain_cfg = make_cfg(["training.batch_size=2"])
    Trainer(plain_cfg).run()
    assert load_checkpoint("checkpoints/model_latest.pt").meta["lr_schedule"] is None
    assert Trainer(plain_cfg).global_step == 20
    with pytest.raises(ValueError, match="same schedule and horizon"):
        Trainer(make_schedule_cfg(["training.epochs=1"]))

    # older checkpoints without the key resume as before
    payload = torch.load("checkpoints/model_latest.pt", weights_only=True)
    del payload["meta"]["lr_schedule"]
    torch.save(payload, "checkpoints/model_latest.pt")
    assert Trainer(make_schedule_cfg(["training.epochs=1"])).global_step == 20


def test_lr_schedule_resume_matches_uninterrupted_lrs_per_step(tmp_path, monkeypatch):
    def cfg():
        out = make_schedule_cfg(["training.max_steps=30", "training.save_every_x_iterations=7"])
        with open_dict(out):
            out.training.lr_schedule.final_fraction = 0.1
        return out

    def record_lrs(trainer, sink):
        apply_lr = trainer._apply_lr

        def wrapped(epoch, step):
            out = apply_lr(epoch, step)
            sink.append(
                {name: float(opt.param_groups[0]["lr"]) for name, opt in trainer.optimizers.items()}
            )
            return out

        monkeypatch.setattr(trainer, "_apply_lr", wrapped)

    straight_dir = tmp_path / "straight"
    straight_dir.mkdir()
    monkeypatch.chdir(straight_dir)
    straight = Trainer(cfg())
    straight_lrs: list[dict[str, float]] = []
    record_lrs(straight, straight_lrs)
    straight.run()
    assert len(straight_lrs) == 30

    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    monkeypatch.chdir(broken_dir)
    first = Trainer(cfg())
    resumed_lrs: list[dict[str, float]] = []
    record_lrs(first, resumed_lrs)
    save = first.save_ckpt

    def interrupt_after_save(**kwargs):
        save(**kwargs)
        raise RuntimeError("interrupted after checkpoint")

    monkeypatch.setattr(first, "save_ckpt", interrupt_after_save)
    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        first.run()
    assert len(resumed_lrs) == 7

    second = Trainer(cfg())
    record_lrs(second, resumed_lrs)
    second.run()
    assert resumed_lrs == straight_lrs


@pytest.mark.parametrize("budget, expected", [(3, 3), (10, 10), (13, 13), (25, 20), (None, 20)])
def test_max_steps_budget_and_final_checkpoint(tmp_path, monkeypatch, budget, expected):
    monkeypatch.chdir(tmp_path)
    value = "null" if budget is None else str(budget)
    trainer = Trainer(
        make_cfg(
            ["training.epochs=2", f"training.max_steps={value}", "training.save_every_x_epoch=5"]
        )
    )
    assert trainer.steps_per_epoch == 10
    steps = []
    original = trainer._step_optimizers

    def step(loss, decoder_active):
        steps.append((trainer.epoch, trainer.step_in_epoch))
        return original(loss, decoder_active)

    monkeypatch.setattr(trainer, "_step_optimizers", step)
    trainer.run()
    assert len(steps) == trainer.global_step == expected
    if budget is None:
        # The default still follows the save cadence without a forced final save.
        assert not Path("checkpoints/model_latest.pt").exists()
        return
    saved_model, ckpt = load_jepa_wm("checkpoints/model_latest.pt")
    assert ckpt.meta["global_step"] == expected
    assert ckpt.meta["epoch"] == math.ceil(expected / trainer.steps_per_epoch)
    assert ckpt.meta["step_in_epoch"] == (expected - 1) % trainer.steps_per_epoch + 1
    assert all(
        torch.equal(value.cpu(), saved_model.state_dict()[key])
        for key, value in trainer.wm.state_dict().items()
    )
    records = [json.loads(line) for line in Path("metrics.train.jsonl").read_text().splitlines()]
    assert records[-1]["global_step"] == expected
    assert "val_loss" in records[-1]
    completed = Trainer(trainer.cfg)
    monkeypatch.setattr(completed, "_step_optimizers", lambda *_: pytest.fail("budget exceeded"))
    completed.run()


@pytest.mark.parametrize("budget, horizon", [(None, 40), (7, 7), (50, 40)])
def test_max_steps_lr_horizon(tmp_path, monkeypatch, budget, horizon):
    monkeypatch.chdir(tmp_path)
    value = "null" if budget is None else str(budget)
    trainer = Trainer(make_schedule_cfg([f"training.max_steps={value}"]))
    assert trainer.total_optimizer_steps == horizon
    assert trainer.warmup_steps == max(1, int(horizon * 0.5))
    trainer._apply_lr(1, horizon - 1)
    expected = warmup_cosine_factor(
        horizon - 1, warmup_steps=trainer.warmup_steps, max_steps=horizon
    )
    assert trainer.optimizers["predictor"].param_groups[0]["lr"] == pytest.approx(
        trainer.base_lrs["predictor"] * expected
    )


def test_max_steps_resume_from_iteration_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg(["training.max_steps=23", "training.save_every_x_iterations=2"])
    trainer = Trainer(cfg)
    save = trainer.save_ckpt

    def interrupt_after_save(**kwargs):
        save(**kwargs)
        raise RuntimeError("interrupted after checkpoint")

    monkeypatch.setattr(trainer, "save_ckpt", interrupt_after_save)
    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        trainer.run()
    assert load_checkpoint("checkpoints/model_latest.pt").meta["global_step"] == 2

    resumed = Trainer(cfg)
    assert resumed.global_step == resumed.step_in_epoch == 2
    assert resumed.epoch == 1
    steps = []
    apply_lr = resumed._apply_lr

    def record_lr(epoch, step):
        steps.append((epoch, step))
        return apply_lr(epoch, step)

    monkeypatch.setattr(resumed, "_apply_lr", record_lr)
    resumed.run()
    assert len(steps) == 21
    assert steps[0] == (1, 2) and steps[-1] == (2, 2)
    assert resumed.total_optimizer_steps == 23
    saved_model, ckpt = load_jepa_wm("checkpoints/model_latest.pt")
    assert ckpt.meta["global_step"] == 23
    assert ckpt.meta["epoch"] == 2 and ckpt.meta["step_in_epoch"] == 3
    assert all(
        torch.equal(value.cpu(), saved_model.state_dict()[key])
        for key, value in resumed.wm.state_dict().items()
    )


def test_null_max_steps_matches_legacy_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    legacy_cfg = make_cfg()
    with open_dict(legacy_cfg):
        del legacy_cfg.training.max_steps
    legacy = Trainer(legacy_cfg)
    legacy.run()
    (tmp_path / "explicit_null").mkdir()
    monkeypatch.chdir(tmp_path / "explicit_null")
    explicit = Trainer(make_cfg(["training.max_steps=null"]))
    explicit.run()
    assert legacy.global_step == explicit.global_step == 10
    assert all(
        torch.equal(value, explicit.wm.state_dict()[key])
        for key, value in legacy.wm.state_dict().items()
    )
    assert load_checkpoint("checkpoints/model_latest.pt").meta["global_step"] == 10


def test_iteration_cadences_count_steps_across_epochs(tmp_path, monkeypatch):
    """With 20 steps per epoch, intervals of 25 and 40 fire at those global
    steps; the 40-step interval equals the whole run."""
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg(
        ["training.save_every_x_iterations=25", "training.log_every_x_iterations=40"]
    )
    trainer = Trainer(cfg)
    assert trainer.steps_per_epoch == 20
    saved, records = [], []
    save = trainer.save_ckpt

    def record_save(**kwargs):
        saved.append(trainer.global_step)
        return save(**kwargs)

    monkeypatch.setattr(trainer, "save_ckpt", record_save)
    trainer.wandb_run = SimpleNamespace(log=lambda d, **k: records.append(d))
    trainer.run()
    assert 25 in saved
    # the step save keeps its own file beside the epoch saves (20 steps per epoch)
    names = sorted(p.name for p in Path("checkpoints").glob("model_*.pt"))
    assert names == ["model_1.pt", "model_2.pt", "model_latest.pt", "model_step25.pt"]
    assert load_checkpoint("checkpoints/model_step25.pt").meta["global_step"] == 25
    assert [r["global_step"] for r in records if "iter" in r] == [40]


def test_step_saves_in_one_epoch_keep_separate_files(tmp_path, monkeypatch):
    """Several step saves inside one epoch each keep their own file."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_schedule_cfg(["training.save_every_x_iterations=8"]))
    assert trainer.steps_per_epoch == 20
    trainer.run()
    # steps 8 and 16 fall in epoch 1; 24, 32 and 40 in epoch 2
    for step in (8, 16, 24, 32, 40):
        ckpt = load_checkpoint(f"checkpoints/model_step{step}.pt")
        assert ckpt.meta["global_step"] == step


def test_null_budget_resumes_mid_epoch_checkpoint(tmp_path, monkeypatch):
    """Without max_steps, a mid-epoch checkpoint resumes at its next batch
    instead of skipping the rest of its epoch."""
    monkeypatch.chdir(tmp_path)
    cfg = make_schedule_cfg(
        ["training.save_every_x_iterations=25", "training.save_every_x_epoch=5"]
    )
    trainer = Trainer(cfg)
    save = trainer.save_ckpt

    def interrupt_after_save(**kwargs):
        save(**kwargs)
        raise RuntimeError("interrupted after checkpoint")

    monkeypatch.setattr(trainer, "save_ckpt", interrupt_after_save)
    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        trainer.run()

    resumed = Trainer(cfg)
    assert (resumed.epoch, resumed.global_step, resumed.step_in_epoch) == (2, 25, 5)
    steps = []
    apply_lr = resumed._apply_lr

    def record_lr(epoch, step):
        steps.append((epoch, step))
        return apply_lr(epoch, step)

    monkeypatch.setattr(resumed, "_apply_lr", record_lr)
    resumed.run()
    assert steps[0] == (2, 5) and len(steps) == 15
    assert resumed.global_step == 40


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true"])
def test_max_steps_rejects_invalid_budget(value):
    with pytest.raises(ValueError, match=r"training\.max_steps"):
        Trainer(make_cfg([f"training.max_steps={value}"]))


# -- training.reshuffle_each_epoch ------------------------------------------

RESHUFFLE = ["training.reshuffle_each_epoch=true", "training.drop_last=true"]


def record_train_batches(trainer, monkeypatch):
    """(epoch, dataset indices) of every training batch the model sees; each
    synthetic window has its own actions, which identify it."""
    dataset = trainer.datasets["train"]
    ids = {dataset[i][1].numpy().tobytes(): i for i in range(len(dataset))}
    seen: list[tuple[int, list[int]]] = []
    forward = trainer.model.forward

    def recording_forward(obs, act, *args, **kwargs):
        if trainer.model.training:
            seen.append((trainer.epoch, [ids[window.cpu().numpy().tobytes()] for window in act]))
        return forward(obs, act, *args, **kwargs)

    monkeypatch.setattr(trainer.model, "forward", recording_forward)
    return seen


def research_iid_batches(num_windows, batch_size, seed, num_batches):
    """The research trainer's ``training.sampler=iid`` batches: one CPU
    generator, a new permutation per pass, each pass's incomplete tail dropped."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batches: list[list[int]] = []
    while len(batches) < num_batches:
        permutation = torch.randperm(num_windows, generator=generator).tolist()
        for start in range(0, num_windows - batch_size + 1, batch_size):
            batches.append(permutation[start : start + batch_size])
            if len(batches) == num_batches:
                break
    return batches


def test_default_sampler_keeps_the_fixed_order_and_the_last_batch(tmp_path, monkeypatch):
    """Off (the key absent or false), every epoch reads the dataset's windows in
    order, as before the option existed, and keeps the short last batch."""
    monkeypatch.chdir(tmp_path)
    legacy_cfg = make_cfg(["training.epochs=2", "training.batch_size=6"])
    with open_dict(legacy_cfg):
        del legacy_cfg.training.reshuffle_each_epoch
        del legacy_cfg.training.reshuffle_seed_offset
    legacy = Trainer(legacy_cfg)
    legacy_seen = record_train_batches(legacy, monkeypatch)
    legacy.run()
    n = len(legacy.datasets["train"])
    assert n == 40 and legacy.train_batch_sampler is None
    assert legacy.dataloaders["train"]._drop_last is False
    assert legacy.steps_per_epoch == 7
    in_order = [list(range(start, min(start + 6, n))) for start in range(0, n, 6)]
    assert legacy_seen == [(epoch, batch) for epoch in (1, 2) for batch in in_order]

    (tmp_path / "explicit_off").mkdir()
    monkeypatch.chdir(tmp_path / "explicit_off")
    explicit = Trainer(
        make_cfg(
            ["training.epochs=2", "training.batch_size=6", "training.reshuffle_each_epoch=false"]
        )
    )
    explicit_seen = record_train_batches(explicit, monkeypatch)
    explicit.run()
    assert explicit_seen == legacy_seen
    assert all(
        torch.equal(value, explicit.wm.state_dict()[key])
        for key, value in legacy.wm.state_dict().items()
    )


def test_reshuffle_reproduces_the_research_sampler(tmp_path, monkeypatch):
    """On: a fresh permutation each epoch from seed + 9999, full batches only,
    and the batch sequence of the research ``iid`` sampler over three epochs."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.epochs=3", "training.batch_size=6", *RESHUFFLE]))
    seen = record_train_batches(trainer, monkeypatch)
    trainer.run()
    assert trainer.steps_per_epoch == 6  # 40 windows: six batches of six, four dropped
    assert trainer.global_step == len(seen) == 18
    assert all(len(batch) == 6 for _, batch in seen)
    orders = [[i for epoch, batch in seen if epoch == e for i in batch] for e in (1, 2, 3)]
    assert all(len(set(order)) == 36 for order in orders)  # no window twice in an epoch
    assert orders[0] != orders[1] != orders[2]
    expected = research_iid_batches(40, 6, seed=0 + 9999, num_batches=18)
    assert [batch for _, batch in seen] == expected
    assert [epoch for epoch, _ in seen] == [1] * 6 + [2] * 6 + [3] * 6


def test_reshuffle_seed_is_the_training_seed_plus_the_offset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shifted = Trainer(
        make_cfg([*RESHUFFLE, "training.seed=3", "training.reshuffle_seed_offset=10"])
    ).train_batch_sampler
    default = Trainer(make_cfg(RESHUFFLE)).train_batch_sampler
    assert shifted is not None and default is not None
    assert (shifted.seed, default.seed) == (13, 9999)
    assert shifted.permutation(1) != default.permutation(1)
    reference = torch.randperm(40, generator=torch.Generator().manual_seed(13)).tolist()
    assert shifted.permutation(1) == reference
    later = shifted.permutation(3)
    assert shifted.permutation(1) == reference  # going back redraws from the seed
    assert shifted.permutation(3) == later


def test_reshuffle_resume_sees_the_remaining_batches(tmp_path, monkeypatch):
    """A run interrupted after a checkpoint two steps into epoch 2 and resumed
    trains on the same batches, in the same order, as an uninterrupted run."""
    overrides = [
        "training.epochs=3",
        "training.batch_size=6",
        "training.save_every_x_epoch=5",
        "training.save_every_x_iterations=8",
        *RESHUFFLE,
    ]
    (tmp_path / "whole").mkdir()
    monkeypatch.chdir(tmp_path / "whole")
    whole = Trainer(make_cfg(overrides))
    whole_seen = record_train_batches(whole, monkeypatch)
    whole.run()

    (tmp_path / "split").mkdir()
    monkeypatch.chdir(tmp_path / "split")
    first = Trainer(make_cfg(overrides))
    first_seen = record_train_batches(first, monkeypatch)
    save = first.save_ckpt

    def interrupt_after_save(**kwargs):
        save(**kwargs)
        raise RuntimeError("interrupted after checkpoint")

    monkeypatch.setattr(first, "save_ckpt", interrupt_after_save)
    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        first.run()
    resumed = Trainer(make_cfg(overrides))
    assert (resumed.epoch, resumed.global_step, resumed.step_in_epoch) == (2, 8, 2)
    resumed_seen = record_train_batches(resumed, monkeypatch)
    resumed.run()
    assert len(whole_seen) == 18 and len(first_seen) == 8
    assert first_seen + resumed_seen == whole_seen


@pytest.mark.parametrize("first_on", [False, True])
def test_resume_refuses_a_flipped_reshuffle(tmp_path, monkeypatch, first_on):
    """The option changes steps per epoch, so a checkpoint's position only holds
    under the setting it was saved with."""
    monkeypatch.chdir(tmp_path)
    first = ["training.epochs=1", "training.save_every_x_epoch=1"]
    flip = [*first, *RESHUFFLE]
    Trainer(make_cfg(flip if first_on else first)).run()
    with pytest.raises(ValueError, match="reshuffle_each_epoch"):
        Trainer(make_cfg(first if first_on else flip))


# -- training.drop_last -------------------------------------------------------

DROP_LAST = ["training.drop_last=true"]


def test_drop_last_drops_the_short_train_batch_only(tmp_path, monkeypatch):
    """On: the same fixed window order, without the incomplete last train batch;
    the validation loader keeps its own."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.epochs=2", "training.batch_size=6", *DROP_LAST]))
    seen = record_train_batches(trainer, monkeypatch)
    trainer.run()
    assert trainer.train_batch_sampler is None
    assert trainer.dataloaders["train"]._drop_last is True
    assert trainer.dataloaders["valid"]._drop_last is False
    assert trainer.steps_per_epoch == 6  # 40 windows: six batches of six, four dropped
    full = [list(range(start, start + 6)) for start in range(0, 36, 6)]
    assert seen == [(epoch, batch) for epoch in (1, 2) for batch in full]


@pytest.mark.parametrize("first_on", [False, True])
def test_resume_refuses_a_flipped_drop_last(tmp_path, monkeypatch, first_on):
    """Like reshuffle_each_epoch, the option changes steps per epoch."""
    monkeypatch.chdir(tmp_path)
    first = ["training.epochs=1", "training.save_every_x_epoch=1", "training.batch_size=6"]
    flip = [*first, *DROP_LAST]
    Trainer(make_cfg(flip if first_on else first)).run()
    with pytest.raises(ValueError, match="drop_last"):
        Trainer(make_cfg(first if first_on else flip))


def test_reshuffle_requires_drop_last(tmp_path, monkeypatch):
    """The reshuffled sampler cannot keep the tail, so the config must say it drops."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"set training\.drop_last=true"):
        Trainer(make_cfg(["training.reshuffle_each_epoch=true"]))


def test_drop_last_needs_one_full_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="drop_last needs at least one full batch"):
        Trainer(make_cfg(["training.batch_size=64", *DROP_LAST]))


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("legacy", [False, True])
def test_resume_refuses_a_changed_window_stride(tmp_path, monkeypatch, stride, legacy):
    """Resume preserves the window population, with legacy checkpoints using stride 1."""
    monkeypatch.chdir(tmp_path)

    def config(value):
        cfg = make_cfg(["training.epochs=1", "training.save_every_x_epoch=1"])
        if value is not None:
            with open_dict(cfg):
                cfg.dataset.window_stride = value
        return cfg

    Trainer(config(stride)).run()
    path = Path("checkpoints/model_latest.pt")
    payload = torch.load(path, weights_only=False)
    assert payload["meta"]["window_stride"] == stride
    assert isinstance(payload["meta"]["window_stride"], int)
    if legacy:
        del payload["meta"]["window_stride"]
        torch.save(payload, path)
    saved_stride = 1 if legacy else stride
    with pytest.raises(ValueError, match=f"dataset.window_stride={saved_stride}"):
        Trainer(config(3 - saved_stride))
    resumed = Trainer(config(None if saved_stride == 1 else saved_stride))
    assert resumed.epoch == 1
    assert resumed.global_step == payload["meta"]["global_step"]
    assert resumed.step_in_epoch == payload["meta"]["step_in_epoch"]


@pytest.mark.parametrize("num_windows", [50, 14, 16])
def test_reshuffle_shards_global_batches_across_processes(num_windows):
    """Under accelerate's batch sharding, the processes' chunks of each step
    make up the single-process global batch, and every process gets as many."""
    from accelerate.data_loader import BatchSamplerShard

    single = EpochPermutationBatchSampler(num_windows, batch_size=8, num_processes=1, seed=7)
    sharded = EpochPermutationBatchSampler(num_windows, batch_size=8, num_processes=2, seed=7)
    shards = [BatchSamplerShard(sharded, num_processes=2, process_index=rank) for rank in (0, 1)]
    steps = num_windows // 8
    assert len(sharded) == steps * 2
    for epoch in (1, 2, 3):
        single.epoch = sharded.epoch = epoch
        per_rank = [list(shard) for shard in shards]
        assert [len(batches) for batches in per_rank] == [steps, steps] == [len(s) for s in shards]
        assert [a + b for a, b in zip(*per_rank, strict=True)] == list(single)
        if num_windows % 8 == 0:
            assert sorted(i for batch in single for i in batch) == list(range(num_windows))


@pytest.mark.parametrize("epoch", [0, -1])
def test_reshuffle_rejects_epochs_before_one(epoch):
    sampler = EpochPermutationBatchSampler(16, batch_size=8, num_processes=2, seed=7)
    with pytest.raises(ValueError, match="epochs count from 1"):
        sampler.permutation(epoch)


def test_reshuffle_with_persistent_workers(tmp_path, monkeypatch):
    try:
        torch.empty(1).share_memory_()
    except RuntimeError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("PyTorch worker shared memory is denied by the sandbox")
        raise
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(
        make_cfg(
            [*RESHUFFLE, "training.epochs=2", "training.batch_size=6", "training.num_workers=1"]
        )
    )
    assert trainer.dataloaders["train"].persistent_workers
    seen = record_train_batches(trainer, monkeypatch)
    trainer.run()
    expected = research_iid_batches(40, 6, seed=9999, num_batches=12)
    assert seen == [(1 if i < 6 else 2, batch) for i, batch in enumerate(expected)]


def spy_frames(forward, seen):
    """``forward`` that first records the frames of each batch it is given."""

    def spying_forward(obs, act, *args, **kwargs):
        seen.append(obs["visual"].clone())
        return forward(obs, act, *args, **kwargs)

    return spying_forward


def test_loader_workers_serve_uint8_frames_the_trainer_finishes_on_the_device(
    tmp_path, monkeypatch
):
    try:
        torch.empty(1).share_memory_()
    except RuntimeError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("PyTorch worker shared memory is denied by the sandbox")
        raise
    import jepa_agent.training.train_jepa_wm as train_module

    finished = []
    finish = train_module.finish_frames

    def recording_finish(frames, transform):
        finished.append(frames.dtype)
        return finish(frames, transform)

    monkeypatch.setattr(train_module, "finish_frames", recording_finish)
    probes: dict[int, int] = {}
    val_probe = Trainer._val_probe

    def counting_probe(self):
        workers = int(self.cfg.training.num_workers)
        probes[workers] = probes.get(workers, 0) + 1
        return val_probe(self)

    monkeypatch.setattr(Trainer, "_val_probe", counting_probe)
    seen: dict[int, list] = {}
    for workers in (0, 1):
        (tmp_path / str(workers)).mkdir()
        monkeypatch.chdir(tmp_path / str(workers))  # its own run directory: no resume
        cfg = make_cfg(
            [
                "training.max_steps=3",
                f"training.num_workers={workers}",
                # a mid-epoch validation probe too, which reads the valid loader's batches
                "training.log_every_x_iterations=2",
                "training.val_batches_per_log=1",
            ]
        )
        cfg.dataset = {"_target_": "training_helpers.load_synthetic_frame_dataset"}
        trainer = Trainer(cfg)
        spy = spy_frames(trainer.model.forward, seen.setdefault(workers, []))
        monkeypatch.setattr(trainer.model, "forward", spy)
        trainer.run()
        assert probes.get(workers)  # the run made a validation probe
        # the main process's dataset, read by open-loop rollouts, still serves finished frames
        assert not trainer.train_traj_dset.frames_uint8
    assert len(seen[1]) == len(seen[0]) > 3  # training batches, then validation
    assert finished == [torch.uint8] * len(seen[1])  # only the worker run's, every batch
    for a, b in zip(seen[0], seen[1], strict=True):
        assert a.dtype == b.dtype == torch.float32
        assert torch.equal(a, b)


@pytest.mark.parametrize("sampler", ["reshuffle", "drop_last"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("start_step", [0, 2])
def test_drop_last_prepared_loader_keeps_all_rank_metrics(
    tmp_path, monkeypatch, sampler, rank, start_step
):
    from accelerate import Accelerator
    from accelerate.data_loader import prepare_data_loader

    monkeypatch.chdir(tmp_path)
    # Exercise real two-rank loader sharding without a process group. Only the
    # collective is simulated; gather_for_metrics still reads the active loader.
    prepare = Accelerator.prepare

    def prepare_with_sharded_loaders(accelerator, obj):
        if isinstance(obj, torch.utils.data.DataLoader):
            return prepare_data_loader(
                obj,
                device=accelerator.device,
                num_processes=2,
                process_index=rank,
                put_on_device=True,
            )
        return prepare(accelerator, obj)

    monkeypatch.setattr(Accelerator, "num_processes", property(lambda self: 2))
    monkeypatch.setattr(Accelerator, "prepare", prepare_with_sharded_loaders)
    cfg = make_cfg([*(RESHUFFLE if sampler == "reshuffle" else DROP_LAST), "training.batch_size=8"])
    with open_dict(cfg):
        cfg.dataset.n_traj = 1
        cfg.dataset.traj_len = 43  # 41 windows: 0 < 41 % 8 < 2
    trainer = Trainer(cfg)
    assert len(trainer.datasets["train"]) == 41
    assert trainer.steps_per_epoch == 5
    assert trainer.dataloaders["train"]._drop_last is True
    assert trainer.dataloaders["valid"]._drop_last is False
    trainer.epoch = 1
    trainer.step_in_epoch = trainer.global_step = start_step
    monkeypatch.setattr(
        trainer.accelerator,
        "gather",
        lambda tensors: {key: torch.tensor([10.0, 20.0]) for key in tensors},
    )
    gather = trainer.accelerator.gather_for_metrics
    last_steps = []

    def check_gather(tensors):
        state = trainer.accelerator.gradient_state
        loader = state.active_dataloader
        assert loader._drop_last is True  # also required on the resumed wrapper
        assert state.remainder == -1
        gathered = gather(tensors)
        assert all(value.tolist() == [10.0, 20.0] for value in gathered.values())
        last_steps.append(state.end_of_dataloader)
        return gathered

    monkeypatch.setattr(trainer.accelerator, "gather_for_metrics", check_gather)
    trainer.train_epoch()
    assert last_steps == [False] * (4 - start_step) + [True]
    assert trainer.global_step == 5
    assert trainer.metrics.means()["train_loss"] == 15.0


def test_reshuffle_needs_one_full_batch():
    with pytest.raises(ValueError, match="full batch"):
        EpochPermutationBatchSampler(5, batch_size=6, num_processes=1, seed=0)


@pytest.mark.parametrize(("every", "expected"), [(1, [1, 2, 3, 4]), (2, [2, 4]), (0, [])])
def test_validate_every_x_epoch_gates_the_epoch_end_validation(
    tmp_path, monkeypatch, every, expected
):
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg(["training.epochs=4", f"training.validate_every_x_epoch={every}"]))
    seen: list[int] = []
    monkeypatch.setattr(trainer, "val_epoch", lambda: seen.append(trainer.epoch))
    trainer.run()
    assert seen == expected


@pytest.mark.parametrize("value", ["-1", "0.5", "-0.5", "false", "null"])
def test_validate_every_x_epoch_rejects_non_integers(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="validate_every_x_epoch"):
        Trainer(make_cfg([f"training.validate_every_x_epoch={value}"]))

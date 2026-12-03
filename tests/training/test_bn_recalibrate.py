"""Tests for opt-in BatchNorm running-statistics recalibration before checkpoint save."""

import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("torchvision")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402
from torch.nn.modules.batchnorm import _BatchNorm  # noqa: E402

from jepa_agent.models.checkpoint import load_checkpoint, load_jepa_wm  # noqa: E402
from jepa_agent.training import Trainer  # noqa: E402

RESNET_OVERRIDES = [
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
    "model/head@model.heads.decoder=none",
    "model/objective=latent",
    "frameskip=1",
    "training.epochs=1",
    "training.batch_size=4",
    "training.num_workers=0",
    "training.mixed_precision=no",
    "training.save_every_x_iterations=0",
]


def _make_resnet_cfg(*extra_overrides):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[*RESNET_OVERRIDES, *extra_overrides])
    with open_dict(cfg):
        cfg.dataset = {"_target_": "training_helpers.load_synthetic_dataset"}
    return cfg


def _make_lewm_cfg(*extra_overrides, n_traj=4, traj_len=12):
    """Small CPU-fast LeWM-style config: ViTEncoder (BN1d projector) + AdaLNPredictor
    (BN1d pred_proj + dropout), single token, no proprio, no decoder."""
    overrides = [
        "model=lewm",
        "training=lewm",
        "model.image_size=32",
        "+model.encoder.patch_size=16",
        "+model.encoder.width=16",
        "+model.encoder.depth=1",
        "+model.encoder.heads=2",
        "+model.encoder.mlp_ratio=2",
        "+model.encoder.proj_hidden_dim=32",
        "+model.encoder.emb_dim=16",
        "model.action_emb_dim=16",
        "model.predictor.num_hist=2",
        "model.predictor.num_pred=1",
        "model.predictor.depth=1",
        "model.predictor.heads=2",
        "model.predictor.dim_head=8",
        "model.predictor.mlp_dim=32",
        "+model.predictor.proj_hidden_dim=32",
        "model.predictor.dropout=0.2",
        "frameskip=1",
        "training.epochs=1",
        "training.batch_size=40",
        "training.num_workers=0",
        "training.mixed_precision=no",
        "training.save_every_x_iterations=0",
        "training.validate_every_x_epoch=0",
        *extra_overrides,
    ]
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    with open_dict(cfg):
        cfg.dataset = {
            "_target_": "training_helpers.load_synthetic_dataset",
            "n_traj": n_traj,
            "traj_len": traj_len,
        }
    return cfg


def _record_train_batches(trainer, monkeypatch):
    """Record (epoch, dataset window indices) for every training forward."""
    dataset = trainer.datasets["train"]
    ids = {dataset[i][1].numpy().tobytes(): i for i in range(len(dataset))}
    seen: list[tuple[int, list[int]]] = []
    forward = trainer.model.forward

    def recording_forward(obs, act, *args, **kwargs):
        if trainer.model.training:
            seen.append((trainer.epoch, [ids[w.cpu().numpy().tobytes()] for w in act]))
        return forward(obs, act, *args, **kwargs)

    monkeypatch.setattr(trainer.model, "forward", recording_forward)
    return seen


def _all_bns(module) -> list[_BatchNorm]:
    return [m for m in module.modules() if isinstance(m, _BatchNorm)]


def _poison_bn_stats(bns: list[_BatchNorm], *, mean: float = 50.0, var: float = 100.0) -> None:
    for bn in bns:
        if bn.running_mean is not None:
            bn.running_mean.fill_(mean)
        if bn.running_var is not None:
            bn.running_var.fill_(var)
        if bn.num_batches_tracked is not None:
            bn.num_batches_tracked.fill_(9999)


@torch.no_grad()
def _batch_stats_outputs(wm, obs, act):
    """Outputs with BNs using the input batch's own statistics and dropout off."""
    prev_modes = {m: m.training for m in wm.modules()}
    prev_stats = [
        (
            bn.running_mean.clone() if bn.running_mean is not None else None,
            bn.running_var.clone() if bn.running_var is not None else None,
            bn.num_batches_tracked.clone() if bn.num_batches_tracked is not None else None,
        )
        for bn in _all_bns(wm)
    ]
    try:
        wm.eval()
        for bn in _all_bns(wm):
            bn.train()
        z = wm.encode(obs)
        z_pred = wm.predict(z[:, : wm.num_hist], act[:, : wm.num_hist])
        return z, z_pred
    finally:
        for bn, (mean, var, count) in zip(_all_bns(wm), prev_stats, strict=True):
            if mean is not None and bn.running_mean is not None:
                bn.running_mean.copy_(mean)
            if var is not None and bn.running_var is not None:
                bn.running_var.copy_(var)
            if count is not None and bn.num_batches_tracked is not None:
                bn.num_batches_tracked.copy_(count)
        for m, was_training in prev_modes.items():
            m.train(was_training)


def _rel_diff(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-8))


@pytest.mark.parametrize("kind", ["lewm", "resnet"])
@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_bn_recalibrate_matches_batch_stats_and_preserves_weights(
    tmp_path, monkeypatch, kind, initial_training_mode
):
    """With N > 0, recalibration aligns eval-mode latents (encoder + predictor) with
    batch-statistics latents, leaves weights unchanged, and restores momentum & mode."""
    monkeypatch.chdir(tmp_path)
    if kind == "lewm":
        cfg = _make_lewm_cfg("training.bn_recalibrate_batches=10")
    else:
        cfg = _make_resnet_cfg(
            "training.batch_size=40",
            "training.bn_recalibrate_batches=10",
            "training.validate_every_x_epoch=0",
        )
    trainer = Trainer(cfg)
    bns = _all_bns(trainer.wm)
    assert bns, "expected BatchNorm layers in test model"

    # Give each BN a distinct momentum and severely stale running stats (mimicking lag).
    orig_momentums = [0.05 + 0.03 * (i % 5) for i in range(len(bns))]
    for bn, mom in zip(bns, orig_momentums, strict=True):
        bn.momentum = mom
    _poison_bn_stats(bns)

    # Fixed batch covering the whole 40-window dataset (batch_size=40 -> 1 full batch).
    obs, act, _state = next(iter(trainer.dataloaders["train"]))
    obs = trainer._finish_frames(obs, "train")

    with torch.no_grad():
        trainer.wm.eval()
        z_stale = trainer.wm.encode(obs)
        z_pred_stale = trainer.wm.predict(
            z_stale[:, : trainer.wm.num_hist], act[:, : trainer.wm.num_hist]
        )
    z_batch, z_pred_batch = _batch_stats_outputs(trainer.wm, obs, act)
    assert _rel_diff(z_stale, z_batch) > 0.5, "poisoned BN stats should produce large eval gap"
    assert _rel_diff(z_pred_stale, z_pred_batch) > 0.5

    params_before = {k: p.detach().clone() for k, p in trainer.wm.named_parameters()}
    trainer.wm.train(initial_training_mode)

    trainer.save_ckpt()

    # Mode, momentum, and every weight are preserved.
    assert trainer.wm.training is initial_training_mode
    assert all(m.training is initial_training_mode for m in trainer.wm.modules())
    assert [bn.momentum for bn in bns] == orig_momentums
    for name, param in trainer.wm.named_parameters():
        assert torch.equal(param, params_before[name]), f"parameter {name} changed"

    # Saved checkpoint matches batch statistics in eval mode (encoder AND predictor).
    saved_wm, _ckpt = load_jepa_wm(Path("checkpoints/model_latest.pt"), device=trainer.device)
    saved_wm.eval()
    with torch.no_grad():
        z_eval = saved_wm.encode(obs)
        z_pred_eval = saved_wm.predict(z_eval[:, : saved_wm.num_hist], act[:, : saved_wm.num_hist])

    # Single batch of 40 windows x 3 frames = 120 samples; Bessel correction sqrt(120/119) ~ 0.4%.
    assert _rel_diff(z_eval, z_batch) < 0.02
    assert _rel_diff(z_pred_eval, z_pred_batch) < 0.02
    for bn in _all_bns(saved_wm):
        assert bn.num_batches_tracked is not None and int(bn.num_batches_tracked.item()) == 1


def test_bn_recalibrate_zero_is_bit_identical_to_legacy_config(tmp_path, monkeypatch):
    """With N = 0 (default), saved state dicts (incl. BN running stats) and subsequent
    training steps are bit-identical to a config without the key."""
    overrides = [
        "training.epochs=1",
        "training.batch_size=4",
        "training.save_every_x_iterations=2",
        "training.validate_every_x_epoch=0",
    ]

    (tmp_path / "legacy").mkdir()
    monkeypatch.chdir(tmp_path / "legacy")
    legacy_cfg = _make_resnet_cfg(*overrides)
    with open_dict(legacy_cfg):
        del legacy_cfg.training.bn_recalibrate_batches
    legacy = Trainer(legacy_cfg)
    legacy.run()
    legacy_ckpt = torch.load(Path("checkpoints/model_latest.pt"), weights_only=True)

    (tmp_path / "zero").mkdir()
    monkeypatch.chdir(tmp_path / "zero")
    zero = Trainer(_make_resnet_cfg(*overrides, "training.bn_recalibrate_batches=0"))
    zero.run()
    zero_ckpt = torch.load(Path("checkpoints/model_latest.pt"), weights_only=True)

    assert legacy_ckpt["meta"] == zero_ckpt["meta"]
    assert set(legacy_ckpt["state_dicts"]) == set(zero_ckpt["state_dicts"])
    for comp, sd in legacy_ckpt["state_dicts"].items():
        assert set(sd) == set(zero_ckpt["state_dicts"][comp])
        for key, tensor in sd.items():
            assert torch.equal(tensor, zero_ckpt["state_dicts"][comp][key]), f"{comp}.{key} differs"

    for key, tensor in legacy.wm.state_dict().items():
        assert torch.equal(tensor, zero.wm.state_dict()[key]), f"final {key} differs"


def test_bn_recalibrate_preserves_rng_state_and_training_data_order(tmp_path, monkeypatch):
    """Mid-epoch recalibration with N > 0 does not alter the training batch sequence
    or Python/NumPy/Torch RNG states."""
    overrides = [
        "training.epochs=2",
        "training.batch_size=6",
        "training.reshuffle_each_epoch=true",
        "training.drop_last=true",
        "training.save_every_x_iterations=3",
        "training.validate_every_x_epoch=0",
    ]

    (tmp_path / "off").mkdir()
    monkeypatch.chdir(tmp_path / "off")
    off = Trainer(_make_resnet_cfg(*overrides, "training.bn_recalibrate_batches=0"))
    seen_off = _record_train_batches(off, monkeypatch)
    off.run()

    (tmp_path / "on").mkdir()
    monkeypatch.chdir(tmp_path / "on")
    on = Trainer(_make_resnet_cfg(*overrides, "training.bn_recalibrate_batches=4"))
    seen_on = _record_train_batches(on, monkeypatch)
    on.run()

    assert seen_on == seen_off

    # Directly verify RNG state around save_ckpt is bit-identical.
    py_before = random.getstate()
    np_before = np.random.get_state()  # noqa: NPY002
    torch_before = torch.random.get_rng_state()
    on.save_ckpt()
    assert random.getstate() == py_before
    np_after = np.random.get_state()  # noqa: NPY002
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_after[0] == np_before[0]
    assert np.array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)


def test_bn_recalibrate_skips_frozen_and_untracked_bns(tmp_path, monkeypatch):
    """Frozen modules (train_encoder=false) and BNs with track_running_stats=False
    keep their statistics untouched while trainable BNs are recalibrated."""
    monkeypatch.chdir(tmp_path)
    cfg = _make_lewm_cfg(
        "model.train_encoder=false",
        "training.bn_recalibrate_batches=5",
    )
    trainer = Trainer(cfg)

    enc_bns = _all_bns(trainer.wm.encoder)
    pred_bns = _all_bns(trainer.wm.predictor)
    assert enc_bns and pred_bns

    # Also add a parameter-free (affine=False) BN inside the frozen encoder and an
    # untracked BN inside the trainable predictor.
    frozen_no_affine = torch.nn.BatchNorm1d(16, affine=False)
    trainer.wm.encoder.visual.frozen_no_affine_bn = frozen_no_affine
    untracked_bn = torch.nn.BatchNorm1d(16, track_running_stats=False, momentum=0.33)
    trainer.wm.predictor.untracked_bn = untracked_bn

    frozen_bns = [*enc_bns, frozen_no_affine]
    _poison_bn_stats(frozen_bns, mean=7.5, var=3.25)
    _poison_bn_stats(pred_bns, mean=50.0, var=100.0)
    enc_snapshots = [
        (
            bn.running_mean.clone(),
            bn.running_var.clone(),
            bn.num_batches_tracked.clone(),
            bn.momentum,
        )
        for bn in frozen_bns
    ]

    trainer.save_ckpt()

    # Frozen encoder BNs (both affine=True and affine=False) are untouched.
    for bn, (mean, var, count, mom) in zip(frozen_bns, enc_snapshots, strict=True):
        assert torch.equal(bn.running_mean, mean)
        assert torch.equal(bn.running_var, var)
        assert torch.equal(bn.num_batches_tracked, count)
        assert bn.momentum == mom

    # Untracked BN still has no running stats and preserved momentum.
    assert untracked_bn.running_mean is None
    assert untracked_bn.running_var is None
    assert untracked_bn.momentum == 0.33

    # Trainable predictor BN was recalibrated away from the poisoned +50/100 values.
    for bn in pred_bns:
        assert bn.num_batches_tracked is not None and int(bn.num_batches_tracked.item()) == 1
        assert bn.running_mean is not None and bn.running_mean.abs().max().item() < 10.0


def test_bn_recalibrate_noop_without_bn_layers(tmp_path, monkeypatch):
    """A model with no BatchNorm layers skips recalibration completely."""
    monkeypatch.chdir(tmp_path)
    cfg = _make_resnet_cfg(
        "training.bn_recalibrate_batches=10", "training.validate_every_x_epoch=0"
    )
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
    trainer = Trainer(cfg)
    assert not _all_bns(trainer.wm)

    encode_calls = 0
    orig_encode = trainer.wm.encode

    def counting_encode(obs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(obs)

    monkeypatch.setattr(trainer.wm, "encode", counting_encode)
    path = trainer.save_ckpt()
    assert path is not None and path.exists()
    assert encode_calls == 0


@pytest.mark.parametrize("value", ["-1", "0.5", "true", "false", "null"])
def test_bn_recalibrate_rejects_invalid_values(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="bn_recalibrate_batches"):
        Trainer(_make_resnet_cfg(f"training.bn_recalibrate_batches={value}"))


def test_bn_recalibrate_non_main_rank_skips_recalibration(tmp_path, monkeypatch):
    """Non-main ranks neither recalibrate nor write; they only take part in the barrier."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(_make_resnet_cfg("training.bn_recalibrate_batches=4"))
    monkeypatch.setattr(type(trainer.accelerator), "is_main_process", property(lambda _self: False))

    events: list[str] = []
    monkeypatch.setattr(trainer, "_recalibrate_bn", lambda: events.append("recalibrate"))
    monkeypatch.setattr(trainer.accelerator, "wait_for_everyone", lambda: events.append("barrier"))

    assert trainer.save_ckpt() is None
    assert events == ["barrier"]
    assert not Path("checkpoints/model_latest.pt").exists()


def test_bn_recalibrate_checkpoint_keeps_norm_stats_and_drop_last(tmp_path, monkeypatch):
    """A checkpoint saved with recalibration on still carries the normalization
    statistics and the drop_last flag."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(
        _make_resnet_cfg("training.bn_recalibrate_batches=2", "training.drop_last=true")
    )
    path = trainer.save_ckpt()
    assert path is not None
    ckpt = load_checkpoint(path)
    assert ckpt.meta["drop_last"] is True
    assert ckpt.norm_stats is not None
    assert set(ckpt.norm_stats) == set(trainer.norm_stats)
    for key, value in trainer.norm_stats.items():
        assert torch.equal(ckpt.norm_stats[key], value)


def _save_on_two_ranks(rank, store, workdir):
    import os
    from datetime import timedelta
    from unittest.mock import patch

    os.chdir(workdir)
    os.environ["ACCELERATE_USE_CPU"] = "true"
    trainer = Trainer(
        _make_resnet_cfg("training.bn_recalibrate_batches=2", "training.validate_every_x_epoch=0")
    )
    bns = trainer._recalibratable_bns()
    _poison_bn_stats(bns, mean=50.0 + rank, var=100.0 + rank)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with (
            patch.object(
                type(trainer.accelerator), "is_main_process", property(lambda _: rank == 0)
            ),
            patch.object(trainer.accelerator, "wait_for_everyone", torch.distributed.barrier),
        ):
            path = trainer.save_ckpt()
        assert (path is not None) == (rank == 0)
        for bn in bns:
            assert bn.num_batches_tracked is not None
            assert bn.num_batches_tracked.item() == 2
            for buffer in (bn.running_mean, bn.running_var, bn.num_batches_tracked):
                copies = [torch.empty_like(buffer) for _ in range(2)]
                torch.distributed.all_gather(copies, buffer)
                assert torch.equal(copies[0], copies[1])
    finally:
        torch.distributed.destroy_process_group()


def test_bn_recalibrate_save_synchronizes_all_ranks(tmp_path):
    torch.multiprocessing.spawn(
        _save_on_two_ranks,
        args=(str(tmp_path / "store"), str(tmp_path)),
        nprocs=2,
        join=True,
    )

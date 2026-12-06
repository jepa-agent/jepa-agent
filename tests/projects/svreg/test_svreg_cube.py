"""The SVReg Cube paper configs, its data pipeline (train-only action statistics,
ImageNet frames) and its recorded goals (projects/svreg/svreg_cube.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

PROJECT = Path(__file__).parents[3] / "projects" / "svreg"
CONFIG_DIR = PROJECT / "configs"


def make_cfg(name):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name)


@pytest.mark.parametrize(
    ("method", "weight", "slow"), [("svreg", 10.0, None), ("slow_svreg", 30.0, 1 / 30)]
)
def test_cube_paper_configs(method, weight, slow):
    cfg = make_cfg(f"paper/cube/{method}")
    assert cfg.env.name == "ogbench_cube_single"
    assert cfg.dataset._target_ == "svreg_cube.load_cube_paper_train_val"
    assert cfg.dataset.val_split == "val"
    assert cfg.dataset.transform._target_ == "svreg_cube.imagenet_transform"
    assert cfg.model.encoder._target_.endswith("SmallResNetGeM")
    assert (cfg.model.encoder.dim, cfg.model.encoder.gem_p) == (384, 3.0)
    assert cfg.model.proprio_encoder is None
    training = cfg.training
    assert (training.batch_size, training.mixed_precision, training.max_steps) == (
        64,
        "bf16",
        50000,
    )
    assert (training.reshuffle_each_epoch, training.reshuffle_seed_offset) == (True, 9999)
    assert (training.validate_every_x_epoch, training.val_batches_per_log) == (0, 0)
    assert float(training.optimizers.encoder.lr) == 1e-4
    assert (
        float(training.optimizers.predictor.lr)
        == float(training.optimizers.action_encoder.lr)
        == 5e-4
    )
    floor = cfg.model.objective.losses.variance_floor
    assert (floor.weight, floor.form, floor.num_slices, floor.slice_seed) == (
        weight,
        "sliced",
        128,
        20260909,
    )
    if slow is None:
        assert floor.slow_groups == 0 and cfg.model.predictor.get("skip") is None
    else:
        assert (floor.slow_groups, floor.slow_blocks) == (8, 1)
        assert floor.slow_weight == pytest.approx(slow)
        assert cfg.model.predictor.skip_gate_init == 0.1

    plan = make_cfg("paper/plan_cube")
    assert plan.dataset.data_path == cfg.dataset.data_path
    assert plan.dataset.val_split == "planning"
    p = plan.planner
    assert (p.num_samples, p.topk, p.opt_steps, p.horizon_env_steps) == (300, 30, 10, 25)
    assert (plan.goal_H, plan.max_replans, plan.agent.n_taken_env_steps, plan.n_evals) == (
        25,
        2,
        25,
        50,
    )
    assert (plan.task_source, plan.success_check, plan.objective.mode) == (
        "cube_recorded",
        "every_env_step",
        "last",
    )
    assert plan.save_task_success is True
    assert plan.raw_action_low is None and plan.raw_action_high is None


@pytest.fixture
def cube(tmp_path):
    """A six-episode Cube collection: train = episodes 0-3, planning = 4-5."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from jepa_agent.data.envs.ogbench.cube_convert import PROPRIO_H5_KEYS
    from jepa_agent.data.lerobot import convert_ogbench_cube

    src = tmp_path / "cube.h5"
    rng = np.random.default_rng(3)
    with h5py.File(src, "w") as f:
        f["ep_offset"] = np.arange(6) * 40
        f["ep_len"] = np.full(6, 40)
        for key, dim in [
            ("qpos", 21),
            ("qvel", 20),
            *zip(PROPRIO_H5_KEYS, (3, 1, 1, 1, 1, 6, 6), strict=True),
        ]:
            f[key] = rng.standard_normal((240, dim))
        f["action"] = rng.standard_normal((240, 5)).astype(np.float32)
        f["action"][39::40] = np.nan
        f["reward"] = np.zeros(240)
        f["pixels"] = rng.integers(0, 256, (240, 8, 8, 3), dtype=np.uint8)
    out = tmp_path / "v3"
    convert_ogbench_cube(
        src, out, splits={"train": [0, 1, 2, 3], "planning": [4, 5]}, preset="ultrafast"
    )
    with h5py.File(src) as f:
        raw = {k: np.asarray(f[k]) for k in ("qpos", "qvel", "action", "pixels")}
    raw["action"] = np.nan_to_num(raw["action"])
    return out, raw


@pytest.fixture
def svreg_cube(monkeypatch):
    pytest.importorskip("torch")  # svreg_cube imports torch at module level
    monkeypatch.syspath_prepend(str(PROJECT))
    import svreg_cube

    yield svreg_cube
    sys.modules.pop("svreg_cube", None)


def test_actions_normalize_with_train_statistics(cube, svreg_cube):
    import torch

    out, raw = cube
    _, datasets = svreg_cube.load_cube_paper_train_val(
        None,
        "ogbench_cube_single",
        str(out),
        val_split="planning",
        num_hist=3,
        num_pred=1,
        frameskip=5,
    )
    train = torch.from_numpy(raw["action"][:160]).double()
    mean = train.mean(0)
    std = (train.square().mean(0) - mean.square()).sqrt()
    for dataset in datasets.values():
        assert torch.equal(dataset.action_mean, mean.float())
        assert torch.equal(dataset.action_std, std.float())
    planning = torch.from_numpy(raw["action"][160:200])
    assert torch.allclose(datasets["valid"].actions[0], (planning - mean.float()) / std.float())
    assert datasets["valid"].states.dtype == torch.float64


class _Stop(Exception):
    pass


def _plan_cfg(out, **dataset):
    from omegaconf import open_dict

    cfg = make_cfg("paper/plan_cube")
    with open_dict(cfg):
        cfg.ckpt_path = "run/checkpoints/model_latest.pt"
        cfg.dataset.data_path = str(out)
        cfg.dataset.transform.img_size = 8
        cfg.dataset.update(dataset)
    return cfg


def _patch_runner(monkeypatch, svreg_cube, norm_stats):
    """run_planning up to the environment: a fake checkpoint, the real loader
    (recorded), then stop."""
    import torch
    from omegaconf import OmegaConf

    from jepa_agent.planning import runner

    ckpt = SimpleNamespace(
        meta={"frameskip": 5, "epoch": 1},
        config=OmegaConf.create({"image_size": 8, "predictor": {"num_hist": 3, "num_pred": 1}}),
        norm_stats=norm_stats,
    )
    monkeypatch.setattr(runner, "load_model", lambda path, device: (torch.nn.Linear(1, 1), ckpt))
    loaded = {}
    original = svreg_cube.load_cube_paper_train_val

    def record(*args, **kwargs):
        loaded["kwargs"] = kwargs
        result = original(*args, **kwargs)
        loaded["datasets"] = result[1]
        return result

    monkeypatch.setattr(svreg_cube, "load_cube_paper_train_val", record)

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(runner, "build_vector_env", stop)
    return runner, loaded


def test_planning_scales_cube_actions_with_the_checkpoints_statistics(
    cube, svreg_cube, monkeypatch, caplog
):
    """Through run_planning: the checkpoint's statistics reach the Cube loader
    and the planning split normalizes with them, not with the training split's."""
    import logging

    import torch

    from jepa_agent.data.stats import identity_stats

    out, raw = cube
    _, plain = svreg_cube.load_cube_paper_train_val(
        None, "ogbench_cube_single", str(out), val_split="planning"
    )
    stats = identity_stats(
        plain["train"].action_dim, plain["train"].state_dim, plain["train"].proprio_dim
    )
    stats["action_mean"], stats["action_std"] = torch.full((5,), 0.5), torch.full((5,), 2.0)
    runner, loaded = _patch_runner(monkeypatch, svreg_cube, stats)
    with (
        caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"),
        pytest.raises(_Stop),
    ):
        runner.run_planning(_plan_cfg(out))
    assert all(torch.equal(loaded["kwargs"]["norm_stats"][k], stats[k]) for k in stats)
    planning = loaded["datasets"]["valid"]
    assert torch.equal(planning.action_mean, stats["action_mean"])
    assert torch.allclose(planning.actions[0], (torch.from_numpy(raw["action"][160:200]) - 0.5) / 2)
    assert any(
        "action_mean" in rec.message for rec in caplog.records
    )  # they differ from the data's


def test_planning_a_legacy_cube_checkpoint_needs_the_train_rule(cube, svreg_cube, monkeypatch):
    import torch

    out, raw = cube
    runner, loaded = _patch_runner(monkeypatch, svreg_cube, None)
    with pytest.raises(ValueError, match=r"\+dataset.stats_from"):
        runner.run_planning(_plan_cfg(out))
    assert loaded == {}
    with pytest.raises(_Stop):
        runner.run_planning(_plan_cfg(out, stats_from="train"))
    assert "norm_stats" not in loaded["kwargs"]
    train = loaded["datasets"]["train"]
    assert torch.allclose(train.action_mean, torch.from_numpy(raw["action"][:160]).mean(0))
    with pytest.raises(ValueError, match="stats_from"):
        svreg_cube.load_cube_paper_train_val(
            None, "ogbench_cube_single", str(out), val_split="planning", stats_from="train_val"
        )


def test_recorded_goals_are_stored_states_and_frames(cube, svreg_cube):
    from jepa_agent.agents.base import ObsGoal
    from jepa_agent.planning.tasks import TASK_SOURCES

    out, raw = cube
    _, datasets = svreg_cube.load_cube_paper_train_val(
        None,
        "ogbench_cube_single",
        str(out),
        val_split="planning",
        num_hist=3,
        num_pred=1,
        frameskip=5,
    )
    ctx = SimpleNamespace(
        dset=datasets["valid"],
        env_name="ogbench_cube_single",
        goal_H=25,
        frameskip=5,
        seed=7,
        n_evals=4,
    )
    spec = TASK_SOURCES["cube_recorded"](cast(Any, ctx))
    assert spec.state_g is not None and spec.gt_actions is not None
    assert isinstance(spec.goal, ObsGoal)
    state = np.concatenate([raw["qpos"], raw["qvel"]], 1)
    starts = [int(np.flatnonzero((state == s).all(1))[0]) for s in spec.state_0]
    assert len(set(starts)) == 4 and all(160 <= r < 240 and (r - 160) % 40 < 15 for r in starts)
    assert sorted(starts) == starts  # in row order
    for i, row in enumerate(starts):
        assert np.array_equal(spec.state_g[i], state[row + 25])
        assert np.array_equal(spec.goal.obs["visual"][i, 0], raw["pixels"][row + 25])
    # two episodes, four tasks: episode-balanced draws take two from each
    assert sorted((r - 160) // 40 for r in starts) == [0, 0, 1, 1]
    assert spec.gt_actions.shape == (4, 5, 25)


def test_success_split_scores_goals_that_move_the_cube(tmp_path, svreg_cube):
    import json

    from jepa_agent.planning.tasks import TaskSpec

    start = np.zeros((4, 41))
    goal = start.copy()
    goal[:, 14] = [0.0, 0.03, 0.04, 0.1]  # cube x displacement in metres
    TaskSpec(
        env_name="ogbench_cube_single",
        state_0=start,
        state_g=goal,
        params=[{} for _ in range(4)],
        goal=None,
        goal_H=25,
        gt_actions=None,
    ).save(tmp_path / "task_spec.npz")
    record = {"final_eval/success_rate": 0.5, "final_eval/task_success": [True, False, True, False]}
    (tmp_path / "logs.json").write_text(json.dumps(record) + "\n")
    assert svreg_cube.success_split(tmp_path) == {"all": 0.5, "ge_4cm": 0.5, "n_ge_4cm": 2, "n": 4}


@pytest.mark.parametrize(
    "options",
    [
        {"frame_cache": False, "frozen_features": None},
        {"frame_cache": True, "frozen_features": "dino"},
        {"window_stride": 2},
        {"views": ["front", "wrist"]},
    ],
)
def test_cube_paper_loader_forwards_loader_options(svreg_cube, monkeypatch, options):
    def load(*args, **kwargs):
        for key, value in options.items():
            assert kwargs[key] == value
        raise _Stop

    monkeypatch.setattr(svreg_cube, "load_ogbench_slice_train_val", load)
    with pytest.raises(_Stop):
        svreg_cube.load_cube_paper_train_val(None, "ogbench_cube_single", "unused", **options)


def test_recorded_goals_restore_raw_proprio(cube, svreg_cube):
    import torch

    from jepa_agent.agents.base import ObsGoal

    out, _ = cube
    _, datasets = svreg_cube.load_cube_paper_train_val(
        None, "ogbench_cube_single", str(out), val_split="planning"
    )
    dset = datasets["valid"]
    raw = dset.proprios.clone()
    mean = torch.full((dset.proprio_dim,), 3.0)
    std = torch.full((dset.proprio_dim,), 2.0)
    dset.set_normalization_stats(
        action=(dset.action_mean, dset.action_std),
        proprio=(mean, std),
        state=(dset.state_mean, dset.state_std),
    )
    ctx = SimpleNamespace(
        dset=dset, env_name="ogbench_cube_single", goal_H=25, frameskip=5, seed=7, n_evals=4
    )
    spec = svreg_cube.from_cube_recorded(ctx)
    assert isinstance(spec.goal, ObsGoal)
    for i, start in enumerate(spec.state_0):
        episode, row = torch.nonzero((dset.states == torch.from_numpy(start)).all(-1))[0]
        goal = row + ctx.goal_H
        actual = torch.from_numpy(spec.goal.obs["proprio"][i, 0])
        torch.testing.assert_close(actual, raw[episode, goal])
        torch.testing.assert_close((actual - mean) / std, dset.proprios[episode, goal])

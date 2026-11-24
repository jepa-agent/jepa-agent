"""run_planning scales the planner's data with the checkpoint's statistics."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")

from omegaconf import OmegaConf  # noqa: E402

from jepa_agent.planning import runner  # noqa: E402

STATS = {
    "action_mean": torch.tensor([0.1, 0.2]),
    "action_std": torch.tensor([1.0, 2.0]),
    "state_mean": torch.zeros(5),
    "state_std": torch.ones(5),
    "proprio_mean": torch.zeros(4),
    "proprio_std": torch.ones(4),
}


class _Stop(Exception):
    pass


def _cfg(task_source="dset"):
    return OmegaConf.create(
        {
            "ckpt_path": "run/checkpoints/model_latest.pt",
            "frameskip": 5,
            "seed": 0,
            "task_source": task_source,
            "dataset": {"_target_": "tests.unused"},
            "planner": {},
            "env": {"name": "pusht", "kwargs": {}},
            "agent": {"per_sample": False},
            "n_evals": 1,
            "wandb": {},
        }
    )


def _patch(monkeypatch, norm_stats):
    model = torch.nn.Linear(1, 1)
    ckpt = SimpleNamespace(
        meta={"frameskip": 5, "epoch": 3},
        config=OmegaConf.create({"image_size": 32, "predictor": {"num_hist": 3, "num_pred": 1}}),
        norm_stats=norm_stats,
    )
    monkeypatch.setattr(runner, "load_model", lambda path, device: (model, ckpt))
    calls = []

    def call(cfg, **kwargs):
        calls.append(kwargs)
        raise _Stop

    monkeypatch.setattr(runner.hydra.utils, "call", call)
    return calls


def test_run_planning_hands_the_checkpoints_statistics_to_the_loader(monkeypatch):
    calls = _patch(monkeypatch, STATS)
    with pytest.raises(_Stop):
        runner.run_planning(_cfg())
    (kwargs,) = calls
    assert kwargs["num_hist"] == 3 and kwargs["frameskip"] == 5
    assert all(torch.equal(kwargs["norm_stats"][key], STATS[key]) for key in STATS)


def test_run_planning_without_recorded_statistics_warns_and_lets_the_loader_compute(
    monkeypatch, caplog
):
    calls = _patch(monkeypatch, None)
    with (
        caplog.at_level(logging.WARNING, logger="jepa_agent.planning.runner"),
        pytest.raises(_Stop),
    ):
        runner.run_planning(_cfg())
    (kwargs,) = calls
    assert "norm_stats" not in kwargs
    assert any("stats_from" in rec.message for rec in caplog.records)


def test_segments_stub_uses_the_checkpoints_statistics(monkeypatch):
    _patch(monkeypatch, STATS)
    seen = {}

    def stub(transform, norm_stats=None):
        seen["stats"] = norm_stats
        raise _Stop

    monkeypatch.setattr(runner, "make_pusht_stats_stub", stub)
    with pytest.raises(_Stop):
        runner.run_planning(_cfg("segments"))
    assert seen["stats"] is STATS

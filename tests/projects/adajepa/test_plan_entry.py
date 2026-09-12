"""End-to-end planning entry point on the real PushT env with a smoke model.

Slow tier: exercises checkpoint save/load -> env construction (Async vector) ->
goal preparation -> the agent loop (open-loop GD) -> final evaluation with
decoder viz output (PNG grid + per-sample mp4)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pymunk")
pytest.importorskip("pygame")
pytest.importorskip("cv2")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from jepa_agent.models.build import build_jepa_wm  # noqa: E402
from jepa_agent.models.checkpoint import save_checkpoint  # noqa: E402
from jepa_agent.planning.tasks import evaluation_environment, read_evaluation  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.env]

REPO_ROOT = Path(__file__).parents[3]


def import_plan_entry():
    spec = importlib.util.spec_from_file_location(
        "adajepa_plan_entry", REPO_ROOT / "projects" / "adajepa" / "plan.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_smoke_checkpoint(path):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "model.image_size=32",
                "model.predictor.num_hist=2",
                "model.predictor.num_pred=1",
                "model.action_emb_dim=4",
                "model.proprio_emb_dim=3",
                "model.predictor.depth=1",
                "model.predictor.heads=2",
                "model.predictor.mlp_dim=16",
            ],
        )
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
        cfg.model.heads.decoder = {"_target_": "training_helpers.SmokeDecoder"}
    # PushT without velocity: proprio is the 2-D agent position, actions are 2-D
    model = build_jepa_wm(cfg.model, action_dim=4, proprio_dim=2)  # frameskip 2 -> 4
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=4,
        proprio_dim=2,
        meta={"epoch": 0, "frameskip": 2},
    )


def test_plan_entry_end_to_end(tmp_path, monkeypatch):
    ckpt_path = tmp_path / "model_smoke.pt"
    make_smoke_checkpoint(ckpt_path)

    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="plan",
            overrides=[
                f"ckpt_path={ckpt_path}",
                "n_evals=2",
                "seed=7",
                "task_source=random_state",
                "goal_H=4",
                "n_plot_samples=1",
                "max_replans=1",
                "agent.n_taken_env_steps=4",
                "planner.horizon_env_steps=4",
                "planner.opt_steps=2",
                "env.kwargs.with_velocity=false",
                "+env.kwargs.render_size=32",
            ],
        )
    with open_dict(cfg):
        cfg.dataset = {"_target_": "training_helpers.load_synthetic_dataset"}

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)

    plan_entry = import_plan_entry()
    logs = plan_entry.run_planning(cfg)

    assert "final_eval/success_rate" in logs
    assert (run_dir / "evaluation.yaml").exists()
    assert (run_dir / "logs.json").exists()
    # decoder viz: final side-by-side grid + per-sample rollout videos
    assert (run_dir / "output_final.png").exists()
    assert list(run_dir.glob("output_final_*.mp4"))

    # A new run restores the saved world and seeds, regardless of the run's
    # default env group and task-generation settings.
    original = read_evaluation(run_dir / "evaluation.yaml")
    cfg.task_source = "file"
    cfg.evaluation_path = str(run_dir / "evaluation.yaml")
    cfg.seed = 999
    cfg.goal_H = 999
    cfg.env.kwargs.color = "Red"
    cfg.n_plot_samples = 0
    reload_dir = tmp_path / "reload"
    reload_dir.mkdir()
    monkeypatch.chdir(reload_dir)
    reloaded_logs = plan_entry.run_planning(cfg)
    assert "final_eval/success_rate" in reloaded_logs
    restored = read_evaluation(reload_dir / "evaluation.yaml")
    assert evaluation_environment(restored) == evaluation_environment(original)
    assert restored["seeds"] == original["seeds"]
    assert restored["goal_H"] == original["goal_H"]
    for key in ("state_0", "eval_goals"):
        np.testing.assert_array_equal(restored[key], original[key])
    with (
        np.load(restored["goal"]["path"], allow_pickle=False) as restored_goal,
        np.load(original["goal"]["path"], allow_pickle=False) as original_goal,
    ):
        np.testing.assert_array_equal(restored_goal["visual"], original_goal["visual"])

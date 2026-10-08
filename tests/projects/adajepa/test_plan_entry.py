"""End-to-end planning entry point on the real PushT env with a small model.

Slow tier: exercises checkpoint save/load -> env construction (Async vector) ->
goal preparation -> the agent loop (open-loop GD) -> final evaluation with
decoder viz output (PNG grid + per-sample mp4)."""

import importlib.util
from pathlib import Path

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
from jepa_agent.models.export import export_weights  # noqa: E402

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
    # a real composed model: the export the plan entry also runs from loads
    # through the package-boundary check, so every target is a class inside
    # jepa_agent — a 1-token from-scratch encoder under the transposed-conv
    # decoder, sized to the env's 32px frames
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "model/encoder=small_resnet_gem",
                "model.encoder.dim=16",
                "model/head@model.heads.decoder=transposed_conv",
                "model.heads.decoder.observation_shape=[3,32,32]",
                "model.heads.decoder.depth=8",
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


@pytest.mark.parametrize("from_export", [False, True], ids=["checkpoint", "export-dir"])
def test_plan_entry_end_to_end(tmp_path, monkeypatch, from_export):
    ckpt_path = tmp_path / "model_smoke.pt"
    make_smoke_checkpoint(ckpt_path)
    if from_export:
        # an export directory is a planner input like a checkpoint file; the
        # plan config leaves frameskip null, so it must come from the export
        ckpt_path = export_weights(ckpt_path, tmp_path / "export")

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
    assert (run_dir / "task_spec.npz").exists()
    assert (run_dir / "logs.json").exists()
    # decoder viz: final side-by-side grid + per-sample rollout videos
    assert (run_dir / "output_final.png").exists()
    assert list(run_dir.glob("output_final_*.mp4"))

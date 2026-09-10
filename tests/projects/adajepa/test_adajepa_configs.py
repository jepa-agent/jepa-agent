"""The paper configs in projects/adajepa/configs compose on top of the packaged
tree via hydra.searchpath — compose-only, no torch needed."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "adajepa" / "configs"


def make_cfg(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def test_train_config_composes():
    cfg = make_cfg("train")
    assert cfg.model.image_size == 224
    assert cfg.training.batch_size == 32
    assert cfg.env.name == "pusht"
    assert cfg.wandb.project == "adajepa"
    # stop-grad-only anticollapse default carries through the project layer
    assert cfg.model.objective.losses.pred_mse.target == "stop-grad"
    assert "curv" not in cfg.model.objective.losses


def test_plan_config_composes():
    cfg = make_cfg("plan", ["ckpt_path=/tmp/x.pt"])
    assert cfg.planner.name == "gd"
    assert cfg.agent.name == "planner"
    assert cfg.objective.mode == "last"
    assert cfg.wandb.project == "adajepa-plan"


def test_adajepa_config_composes():
    cfg = make_cfg("adajepa", ["ckpt_path=/tmp/x.pt", "segments_path=/tmp/segments.pkl"])
    assert cfg.agent.name == "adajepa"
    assert cfg.agent.per_sample is True
    assert cfg.agent.adapt.replay_buffer == "recent5"
    assert cfg.planner._target_.endswith("GDPlanner")
    assert cfg.objective.mode == "staged"
    assert cfg.goal_source == "segments"
    assert cfg.decode_for_viz is False


def test_adajepa_config_swaps_to_cem_arm():
    cfg = make_cfg(
        "adajepa",
        ["ckpt_path=/tmp/x.pt", "segments_path=/tmp/s.pkl", "planner=cem"],
    )
    assert cfg.planner.name == "cem"
    assert cfg.planner._target_.endswith("CEMPlanner")
    # the paper protocol from the primary config survives the group swap
    assert cfg.agent.name == "adajepa"
    assert cfg.goal_source == "segments" and cfg.objective.mode == "staged"


def test_frozen_baseline_arm_override():
    cfg = make_cfg(
        "adajepa",
        [
            "ckpt_path=/tmp/x.pt",
            "segments_path=/tmp/s.pkl",
            "agent.adapt.lr=0",
            "agent.adapt.steps=0",
        ],
    )
    assert cfg.agent.adapt.lr == 0 and cfg.agent.adapt.steps == 0


@pytest.mark.parametrize("name", ["train", "plan", "adajepa"])
def test_project_configs_declare_searchpath(name):
    """chdir + searchpath make entry points runnable from anywhere."""
    text = (CONFIG_DIR / f"{name}.yaml").read_text()
    assert "pkg://jepa_agent.configs" in text
    assert "chdir: true" in text

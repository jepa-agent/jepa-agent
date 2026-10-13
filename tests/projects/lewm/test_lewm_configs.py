"""The LeWM project configs compose on top of the packaged tree."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "lewm" / "configs"


def make_cfg(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def test_train_composes_the_lewm_recipe_on_pusht():
    cfg = make_cfg("train")
    assert cfg.model.encoder._target_.endswith("ViTEncoder")
    assert cfg.model.predictor._target_.endswith("AdaLNPredictor")
    assert cfg.model.proprio_encoder is None and not cfg.model.get("heads")
    losses = cfg.model.objective.losses
    assert losses.pred_mse.target == "online"
    assert losses.sigreg.per_frame is True and losses.sigreg.weight == 0.09
    assert cfg.training.epochs == 10 and cfg.training.batch_size == 128
    assert cfg.env.name == "pusht" and cfg.frameskip == 5


# LeWM's own CEM (le-wm config/eval): samples, iterations, top-k, variance, horizon
THEIR_CEM = {"num_samples": 300, "opt_steps": 30, "topk": 30, "var_scale": 1}


@pytest.mark.parametrize(
    ("name", "planner", "objective", "replans", "taken", "check", "settings"),
    [
        ("plan_gd", "gd", "last", 1, 25, "block_end", {}),
        ("plan_cem", "cem", "last", 1, 25, "block_end", {}),
        ("plan_mpc", "gd", "staged", 20, 5, "block_end", {}),
        ("plan_lewm_cem", "cem", "last", 2, 25, "every_env_step", THEIR_CEM),
    ],
)
def test_plan_configs(name, planner, objective, replans, taken, check, settings):
    cfg = make_cfg(name, ["ckpt_path=x"])
    assert cfg.planner.name == planner and cfg.objective.mode == objective
    assert cfg.max_replans == replans and cfg.agent.n_taken_env_steps == taken
    assert cfg.env.name == "pusht" and cfg.goal_H == 25 and cfg.success_check == check
    assert cfg.planner.horizon_env_steps == 25
    assert {k: cfg.planner[k] for k in settings} == settings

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
    assert cfg.training.epochs == 10 and cfg.training.batch_size == 128
    assert cfg.env.name == "pusht" and cfg.frameskip == 5


@pytest.mark.parametrize(
    ("name", "planner", "objective", "replans", "taken"),
    [
        ("plan_gd", "gd", "last", 1, 25),
        ("plan_cem", "cem", "last", 1, 25),
        ("plan_mpc", "gd", "staged", 20, 5),
        ("plan_lewm_cem", "cem", "last", 2, 25),
    ],
)
def test_plan_configs(name, planner, objective, replans, taken):
    cfg = make_cfg(name, ["ckpt_path=x"])
    assert cfg.planner.name == planner and cfg.objective.mode == objective
    assert cfg.max_replans == replans and cfg.agent.n_taken_env_steps == taken
    assert cfg.env.name == "pusht" and cfg.goal_H == 25


def test_lewm_cem_uses_their_solver_settings():
    cfg = make_cfg("plan_lewm_cem", ["ckpt_path=x"])
    p = cfg.planner
    assert (p.num_samples, p.opt_steps, p.topk, p.var_scale, p.horizon_env_steps) == (
        300,
        30,
        30,
        1,
        25,
    )
    assert cfg.success_check == "every_env_step"

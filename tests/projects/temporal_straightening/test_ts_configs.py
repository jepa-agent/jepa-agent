"""The temporal-straightening paper configs compose on top of the packaged tree
via hydra.searchpath — compose-only, no torch needed."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "temporal-straightening" / "configs"


def make_cfg(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def test_baseline_train_composes_without_regularizers():
    cfg = make_cfg("train")
    assert cfg.env.name == "point_maze"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"
    assert cfg.wandb.project == "temporal-straightening"
    # baseline arm: stop-grad only
    assert cfg.model.target._target_.endswith("StopGradTarget")
    assert cfg.model.regularizers == {}


def test_straighten_arm_composes_curvature():
    cfg = make_cfg("straighten")
    assert set(cfg.model.regularizers) == {"curvature"}
    curvature = cfg.model.regularizers.curvature
    assert curvature._target_ == "jepa_agent.training.losses.Curvature"
    assert curvature.mode == "cos"
    assert curvature.weight == 0.1
    # the per-encoder pooled variant is a one-line override
    cfg = make_cfg("straighten", ["model.regularizers.curvature.mode=aggcos"])
    assert cfg.model.regularizers.curvature.mode == "aggcos"


def test_plan_gd_is_single_replan_open_loop():
    cfg = make_cfg("plan_gd", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 1
    assert cfg.agent.n_taken_env_steps == 25
    assert cfg.planner._target_.endswith("GDPlanner")
    assert cfg.planner.horizon_env_steps == 25
    assert cfg.planner.sample_type == "zero" and cfg.planner.lr == 0.1
    assert cfg.env.sync_only is True  # point maze vectorizes in-process


def test_plan_cem_swaps_planner():
    cfg = make_cfg("plan_cem", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 1
    assert cfg.planner._target_.endswith("CEMPlanner")
    assert cfg.planner.num_samples == 200 and cfg.planner.opt_steps == 10


def test_plan_mpc_is_closed_loop():
    cfg = make_cfg("plan_mpc", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 20
    assert cfg.agent.n_taken_env_steps == 5
    assert cfg.planner._target_.endswith("GDPlanner")
    assert cfg.planner.horizon_env_steps == 25


@pytest.mark.parametrize(
    ("env", "dataset_target"),
    [
        ("point_maze_medium", "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"),
        ("tworoom", "jepa_agent.data.envs.tworoom.load_tworoom_slice_train_val"),
        ("pusht", "jepa_agent.data.envs.pusht.load_pusht_slice_train_val"),
    ],
)
def test_task_suite_swaps(env, dataset_target):
    cfg = make_cfg("plan_gd", [f"env={env}", f"dataset={env}", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == env
    assert cfg.dataset._target_ == dataset_target


@pytest.mark.parametrize("name", ["train", "straighten", "plan_gd", "plan_cem", "plan_mpc"])
def test_project_configs_declare_searchpath(name):
    text = (CONFIG_DIR / f"{name}.yaml").read_text()
    assert "pkg://jepa_agent.configs" in text
    assert "chdir: true" in text


def test_maniskill_arms_compose():
    cfg = make_cfg("maniskill")
    assert cfg.env.name == "maniskill_pickcube"
    assert cfg.dataset._target_ == ("jepa_agent.data.envs.maniskill.load_maniskill_slice_train_val")
    assert cfg.frameskip == 1
    assert cfg.training.epochs == 60 and cfg.training.batch_size == 8
    # TS ManiSkill spec: dino_channel encoder, no decoder, no proprio
    assert cfg.model.encoder.projector == "channel"
    assert cfg.model.encoder.agg_type == "mlp" and cfg.model.encoder.agg_out_dim == 128
    assert cfg.model.decoder is None and cfg.model.proprio_encoder is None
    assert cfg.model.regularizers == {}

    cfg = make_cfg(
        "maniskill_straighten",
        [
            "env=maniskill_pokecube",
            "dataset=maniskill_pokecube",
            "model.regularizers.curvature.mode=aggcos",
            "model.regularizers.curvature.weight=1e-3",
        ],
    )
    assert cfg.env.name == "maniskill_pokecube"
    assert cfg.dataset.env_name == "maniskill_pokecube"
    curvature = cfg.model.regularizers.curvature
    assert curvature.mode == "aggcos" and curvature.weight == 1e-3


def test_dmc_reacher_arms_compose():
    cfg = make_cfg("dmc_reacher")
    assert cfg.env.name == "dmc_reacher_hard"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.frameskip == 5
    assert cfg.training.epochs == 20 and cfg.training.batch_size == 32
    assert cfg.training.encoder_lr == 1e-6
    assert cfg.model.encoder.projector == "channel"
    assert cfg.model.proprio_encoder is not None
    assert cfg.model.regularizers == {}

    cfg = make_cfg("dmc_reacher_straighten")
    assert cfg.training.encoder_lr == 1e-5
    curvature = cfg.model.regularizers.curvature
    assert curvature.mode == "aggcos" and curvature.weight == 0.1


@pytest.mark.parametrize(
    ("baseline", "straightened", "env_name"),
    [
        ("dmc_cartpole", "dmc_cartpole_straighten", "dmc_cartpole_swingup"),
        ("dmc_ball_in_cup", "dmc_ball_in_cup_straighten", "dmc_ball_in_cup_catch"),
    ],
)
def test_new_dmc_arms_compose(baseline, straightened, env_name):
    cfg = make_cfg(baseline)
    assert cfg.env.name == cfg.dataset.env_name == env_name
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.frameskip == 5
    assert cfg.training.epochs == 20 and cfg.training.batch_size == 32
    assert cfg.training.encoder_lr == 1e-6
    assert cfg.model.encoder.projector == "channel"
    assert cfg.model.proprio_encoder is not None
    assert cfg.model.regularizers == {}

    cfg = make_cfg(straightened)
    assert cfg.env.name == cfg.dataset.env_name == env_name
    assert cfg.training.encoder_lr == 1e-5
    curvature = cfg.model.regularizers.curvature
    assert curvature.mode == "aggcos" and curvature.weight == 0.1

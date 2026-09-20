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
    assert cfg.model.objective.losses.pred_mse.target == "stop-grad"
    assert "curv" not in cfg.model.objective.losses


def test_straighten_arm_composes_curvature():
    cfg = make_cfg("straighten")
    curv = cfg.model.objective.losses.curv
    assert curv._target_ == "jepa_agent.models.objectives.Curv"
    assert curv.head is None  # per-token curvature (legacy mode=cos)
    assert curv.weight == 0.1
    # the pooled variant (legacy aggcos): one recipe registers the head and names it
    # in the term, so the two cannot drift apart; in_dim follows the encoder width
    cfg = make_cfg("straighten", ["model/encoder=resnet_spatial", "+model/loss=curv_pooled"])
    curv = cfg.model.objective.losses.curv
    assert curv.head in cfg.model.heads
    assert cfg.model.heads[curv.head]._target_.endswith("MLPPoolHead")
    assert cfg.model.heads.agg.in_dim == 8 and cfg.model.heads.agg.out_dim == 128
    assert curv.weight == 0.1  # the recipe never touches the parent's weight
    cfg = make_cfg("straighten", ["model/encoder=dino_channel", "+model/loss=curv_pooled"])
    assert cfg.model.heads.agg.in_dim == 8
    cfg = make_cfg("straighten", ["+model/loss=curv_pooled"])
    assert cfg.model.heads.agg.in_dim == 384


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
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert not cfg.model.heads.decoder and cfg.model.proprio_encoder is None
    assert list(cfg.model.objective.losses) == ["pred_mse"]

    cfg = make_cfg(
        "maniskill_straighten",
        [
            "env=maniskill_pokecube",
            "dataset=maniskill_pokecube",
            "+model/loss=curv_pooled",
            "model.objective.losses.curv.weight=1e-3",
        ],
    )
    assert cfg.env.name == "maniskill_pokecube"
    assert cfg.dataset.env_name == "maniskill_pokecube"
    # the pooled head trains in its own group at the encoder rate, as the paper code did
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 1e-3
    assert cfg.model.heads.agg.in_dim == 8 and not cfg.model.heads.decoder


def test_dmc_reacher_arms_compose():
    cfg = make_cfg("dmc_reacher")
    assert cfg.env.name == "dmc_reacher_hard"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.frameskip == 5
    assert cfg.training.epochs == 20 and cfg.training.batch_size == 32
    assert cfg.training.encoder_lr == 1e-6
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert cfg.model.proprio_encoder is not None
    assert "curv" not in cfg.model.objective.losses

    cfg = make_cfg("dmc_reacher_straighten")
    assert cfg.training.encoder_lr == 1e-5
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 0.1
    assert cfg.model.heads.agg.in_dim == 8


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
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert cfg.model.proprio_encoder is not None
    assert "curv" not in cfg.model.objective.losses

    cfg = make_cfg(straightened)
    assert cfg.env.name == cfg.dataset.env_name == env_name
    assert cfg.training.encoder_lr == 1e-5
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 0.1
    assert cfg.model.heads.agg.in_dim == 8


def test_ogbench_arms_compose():
    cfg = make_cfg("ogbench")
    assert cfg.env.name == "ogbench_point_maze"
    assert cfg.frameskip == 1
    # same spec as the ManiSkill arms: dino_channel encoder, no decoder, no proprio
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert not cfg.model.heads.decoder and cfg.model.proprio_encoder is None
    assert list(cfg.model.objective.losses) == ["pred_mse"]

    cfg = make_cfg(
        "ogbench_straighten", ["env=ogbench_point_bottleneck", "dataset=ogbench_point_bottleneck"]
    )
    assert cfg.env.name == "ogbench_point_bottleneck"
    curv = cfg.model.objective.losses.curv
    assert curv.head is None and curv.weight == 0.01

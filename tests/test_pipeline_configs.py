"""Composition tests for the train/plan roots and their config groups.

Compose-only (no torch): these guarantee every documented CLI override resolves
from the installed package.
"""

import pytest
from hydra import compose, initialize_config_module


def make_cfg(name, overrides=None):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name=name, overrides=overrides or [])


def test_train_root_composes():
    cfg = make_cfg("train")
    assert cfg.frameskip == 5
    assert cfg.training.batch_size == 32
    assert cfg.model.image_size == 224
    assert cfg.env.name == "pusht"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.pusht.load_pusht_slice_train_val"
    # dataset transform tracks the model's image size
    assert cfg.dataset.transform.img_size == 224
    assert cfg.wandb.mode == "disabled"


def test_optimizer_groups_compose_and_follow_the_lr_anchors():
    """training.optimizers names every component by world-model path; the scalar
    lr keys stay the CLI knobs and feed the groups through interpolation."""
    cfg = make_cfg("train", ["training.encoder_lr=1e-6"])
    groups = cfg.training.optimizers
    assert set(groups) == {"encoder", "proprio_encoder", "action_encoder", "predictor", "decoder"}
    assert list(groups.encoder.modules) == ["encoder.visual"]
    assert list(groups.proprio_encoder.modules) == ["encoder.proprio"]
    assert list(groups.decoder.modules) == ["heads.decoder"]
    assert groups.encoder.lr == 1e-6 and groups.decoder.lr == 3e-4
    assert {g.optimizer for g in groups.values()} <= {"Adam", "AdamW"}

    # the pooled-curvature recipe brings the agg head's group along, at the encoder rate
    pooled = make_cfg(
        "train",
        [
            "+model/loss@model.objective.losses.curv=curv",
            "+model/loss=curv_pooled",
            "training.encoder_lr=1e-6",
        ],
    )
    assert list(pooled.training.optimizers.agg.modules) == ["heads.agg"]
    assert pooled.training.optimizers.agg.lr == 1e-6
    assert "head_lr" not in pooled.training and "objective_lr" not in pooled.training


def test_train_dataset_transform_follows_model_image_size():
    cfg = make_cfg("train", ["model.image_size=448"])
    assert cfg.dataset.transform.img_size == 448


def test_plan_root_composes_without_model_node():
    cfg = make_cfg("plan", ["ckpt_path=/tmp/x.pt"])
    assert "model" not in cfg
    # oc.select falls back when there is no model node
    assert cfg.dataset.transform.img_size == 224
    assert cfg.planner._target_ == "jepa_agent.planning.planners.gd.GDPlanner"
    assert cfg.agent.name == "planner" and cfg.agent.adapt is None
    assert cfg.max_replans == 20
    assert cfg.objective.mode == "last"
    assert cfg.seed == 100
    assert cfg.shift.shape is None and cfg.shift.visual is None


@pytest.mark.parametrize(
    ("option", "target"),
    [
        ("gd", "jepa_agent.planning.planners.gd.GDPlanner"),
        ("cem", "jepa_agent.planning.planners.cem.CEMPlanner"),
    ],
)
def test_planner_group_options(option, target):
    cfg = make_cfg("plan", [f"planner={option}", "ckpt_path=/tmp/x.pt"])
    assert cfg.planner._target_ == target
    assert cfg.planner.name == option
    assert cfg.planner.horizon_env_steps == 25
    assert "eval_every" not in cfg.planner  # planners never touch the env


@pytest.mark.parametrize("planner", ["gd", "cem"])
def test_adajepa_agent_carries_adaptation_config(planner):
    """The adaptation block is orthogonal to the planner arm."""
    cfg = make_cfg("plan", ["agent=adajepa", f"planner={planner}", "ckpt_path=/tmp/x.pt"])
    assert cfg.agent.per_sample is True
    assert cfg.agent.n_taken_env_steps == 5
    assert cfg.agent.adapt.steps == 1
    assert cfg.agent.adapt.replay_buffer == "recent5"
    assert cfg.agent.adapt.encoder_lr == 1e-5
    if planner == "gd":
        assert cfg.planner.sample_type == "zero"
    else:
        assert cfg.planner.num_samples == 200


@pytest.mark.parametrize("mode", ["last", "all", "staged"])
def test_objective_group_options(mode):
    cfg = make_cfg("plan", [f"objective={mode}", "ckpt_path=/tmp/x.pt"])
    assert cfg.objective.mode == mode
    assert cfg.objective._target_ == "jepa_agent.planning.objectives.create_objective_fn"


def test_env_group_pushobj():
    cfg = make_cfg("plan", ["env=pushobj", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == "pushobj"
    assert cfg.env.kwargs.with_velocity is True


def test_env_group_tworoom():
    cfg = make_cfg("plan", ["env=tworoom", "dataset=tworoom", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == "tworoom"
    assert cfg.env.sync_only is True
    assert cfg.dataset._target_ == "jepa_agent.data.envs.tworoom.load_tworoom_slice_train_val"
    assert cfg.dataset.transform.img_size == 224


@pytest.mark.parametrize(
    ("option", "maze"), [("point_maze", "u_maze"), ("point_maze_medium", "medium")]
)
def test_env_group_point_maze(option, maze):
    cfg = make_cfg("plan", [f"env={option}", f"dataset={option}", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == option
    assert cfg.env.kwargs.maze == maze
    assert cfg.env.sync_only is True
    assert cfg.dataset._target_ == "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"
    assert cfg.dataset.data_path.endswith(option)


def test_shift_override():
    cfg = make_cfg(
        "plan",
        ["ckpt_path=/tmp/x.pt", "shift.visual={corruption: blur}", "shift.shape={shape: L}"],
    )
    assert cfg.shift.visual.corruption == "blur"
    assert cfg.shift.shape.shape == "L"

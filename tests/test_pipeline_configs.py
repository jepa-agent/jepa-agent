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


def test_env_group_dmc_reacher_hard():
    cfg = make_cfg(
        "plan",
        ["env=dmc_reacher_hard", "dataset=dmc_reacher_hard", "ckpt_path=/tmp/x.pt"],
    )
    assert cfg.env.name == "dmc_reacher_hard"
    assert cfg.env.kwargs.action_repeat == 2
    assert cfg.env.kwargs.render_size == 84
    assert cfg.env.kwargs.hide_target is True
    assert cfg.env.sync_only is True
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.dataset.env_name == cfg.env.name
    assert cfg.dataset.action_repeat == cfg.env.kwargs.action_repeat == 2
    assert cfg.dataset.data_path.endswith("dmc/reacher_hard")

    train_cfg = make_cfg("train", ["env=dmc_reacher_hard", "dataset=dmc_reacher_hard"])
    assert train_cfg.env.name == "dmc_reacher_hard"
    assert train_cfg.dataset.transform.img_size == train_cfg.model.image_size == 224


@pytest.mark.parametrize(
    ("option", "data_suffix"),
    [
        ("dmc_cartpole_swingup", "dmc/cartpole_swingup"),
        ("dmc_ball_in_cup_catch", "dmc/ball_in_cup_catch"),
    ],
)
def test_new_dmc_env_groups(option, data_suffix):
    cfg = make_cfg("plan", [f"env={option}", f"dataset={option}", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == option
    assert cfg.env.kwargs.action_repeat == 2
    assert cfg.env.kwargs.render_size == 84
    assert cfg.env.sync_only is True
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.dataset.env_name == option
    assert cfg.dataset.data_path.endswith(data_suffix)

    train_cfg = make_cfg("train", [f"env={option}", f"dataset={option}"])
    assert train_cfg.dataset.transform.img_size == train_cfg.model.image_size == 224


def test_shift_override():
    cfg = make_cfg(
        "plan",
        ["ckpt_path=/tmp/x.pt", "shift.visual={corruption: blur}", "shift.shape={shape: L}"],
    )
    assert cfg.shift.visual.corruption == "blur"
    assert cfg.shift.shape.shape == "L"

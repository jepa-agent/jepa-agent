from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "projects/yolo-jepa/configs"


@pytest.mark.parametrize("maze,preset", [("umaze", "u_maze"), ("medium", "medium")])
@pytest.mark.parametrize(
    "suffix,style", [("", "sparse"), ("_uniform", "uniform"), ("_dense", "dense")]
)
@pytest.mark.parametrize("family", ["", "_uni"])
def test_ego_configs_preserve_recipe(maze, preset, suffix, style, family):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        base = compose(config_name="pointmaze_umaze_ego")
        cfg = compose(config_name=f"pointmaze_{maze}_ego{family}{suffix}")
        plan = compose(
            config_name=f"plan_pointmaze_{maze}_ego{family}{suffix}", overrides=["ckpt_path=dummy"]
        )
    for key in ("model", "training"):
        assert OmegaConf.to_container(cfg[key]) == OmegaConf.to_container(base[key])
    assert cfg.frameskip == 1
    assert cfg.env.kwargs.maze == plan.env.kwargs.maze == preset
    assert cfg.env.kwargs.view == plan.env.kwargs.view == "egocentric"
    assert cfg.env.kwargs.wall_style == plan.env.kwargs.wall_style == style
    assert cfg.env.kwargs.ego_fovy == plan.env.kwargs.ego_fovy == 120
    assert cfg.env.kwargs.ego_cam_height == plan.env.kwargs.ego_cam_height == 0.3
    assert (
        cfg.env.kwargs.n_landmarks == plan.env.kwargs.n_landmarks == (4 if maze == "umaze" else 6)
    )
    assert f"ego{family}_{style}_yolo" in cfg.dataset.data_path
    assert cfg.dataset.data_path == plan.dataset.data_path
    assert cfg.dataset.valid_data_path == plan.dataset.valid_data_path
    assert cfg.dataset.data_path != cfg.dataset.valid_data_path
    assert plan.task_source == "pointmaze_recorded"
    assert plan.frameskip == 5 and plan.goal_H == 50
    assert plan.dataset.normalize_action is False
    assert plan.dataset._target_.endswith("load_point_maze_ego_planning")

    if family:
        assert cfg.env.kwargs.action_mode == plan.env.kwargs.action_mode == "unicycle"
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
            world = compose(config_name=f"pointmaze_{maze}_ego{suffix}")
            world_plan = compose(
                config_name=f"plan_pointmaze_{maze}_ego{suffix}", overrides=["ckpt_path=dummy"]
            )
        for uni, original in ((cfg, world), (plan, world_plan)):
            actual = OmegaConf.to_container(uni)
            expected = OmegaConf.to_container(original)
            actual["env"]["kwargs"].pop("action_mode")
            for key in ("data_path", "valid_data_path"):
                actual["dataset"][key] = actual["dataset"][key].replace("_ego_uni_", "_ego_")
            assert actual == expected


@pytest.mark.parametrize("maze", ["umaze", "medium"])
@pytest.mark.parametrize("suffix", ["", "_uniform", "_dense"])
@pytest.mark.parametrize("family", ["", "_uni"])
@pytest.mark.parametrize("prefix", ["", "plan_"])
def test_r25_config_matches_legacy_except_geometry_and_paths(maze, suffix, family, prefix):
    name = f"{prefix}pointmaze_{maze}_ego{family}{suffix}"
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        overrides = ["ckpt_path=dummy"] if prefix else []
        legacy = compose(config_name=name, overrides=overrides)
        cfg = compose(config_name=name + "_r25", overrides=overrides)
    actual = OmegaConf.to_container(cfg)
    expected = OmegaConf.to_container(legacy)
    if prefix == "plan_" and family == "_uni":
        assert actual["env"]["kwargs"].pop("success_heading_tol") is None
    assert actual["env"]["kwargs"].pop("agent_radius") == 0.25
    assert actual["env"]["kwargs"].pop("ego_cam_back") == 0.2
    for key in ("data_path", "valid_data_path"):
        assert "_r25_yolo_" in actual["dataset"][key]
        actual["dataset"][key] = actual["dataset"][key].replace("_r25_yolo_", "_yolo_")
    assert actual == expected


def test_recipes_only_use_main_training_keys_and_resolvable_targets():
    import ast
    import inspect

    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        base = compose(config_name="pointmaze_umaze_ego")
        # Read the packaged base schema without importing the torch trainer.
        schema = OmegaConf.load(
            CONFIG_DIR.parents[2] / "src/jepa_agent/configs/training/default.yaml"
        )
        assert set(base.training) <= set(schema)
        for path in CONFIG_DIR.glob("*pointmaze_*_ego*.yaml"):
            cfg = compose(config_name=path.stem, overrides=["ckpt_path=dummy"])
            assert set(cfg.env.kwargs) <= set(inspect.signature(PointMazeAgentEnv).parameters)
            text = OmegaConf.to_yaml(cfg)
            assert not any(key in text for key in ("token_layout", "start_step", "mahalanobis"))
            module, function = cfg.dataset._target_.rsplit(".", 1)
            source = CONFIG_DIR.parents[2] / "src" / (module.replace(".", "/") + ".py")
            tree = ast.parse(source.read_text())
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body
            )

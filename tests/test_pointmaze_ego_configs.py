"""Packaged egocentric groups and examples compose without torch or a simulator."""

import ast
from importlib.resources import files
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir, initialize_config_module
from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra.core.config_search_path import SearchPathQuery
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


def make_cfg(name, overrides=()):
    if name not in ("train_point_maze_ego", "plan_point_maze_ego"):
        with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
            return compose(config_name=name, overrides=list(overrides))
    project = Path(__file__).parents[1] / "projects" / "temporal-straightening" / "configs"
    with initialize_config_dir(config_dir=str(project), version_base="1.3"):
        loader = GlobalHydra.instance().config_loader()
        assert isinstance(loader, ConfigLoaderImpl)
        search_path = loader.get_search_path()
        # Match Hydra's --config-dir insertion, including primary-config lookup.
        search_path.prepend(
            provider="command-line",
            path=f"file://{files('jepa_agent.configs')}",
            anchor=SearchPathQuery(provider="schema"),
        )
        loader.repository.initialize_sources(search_path)
        return compose(config_name=name, overrides=list(overrides))


@pytest.mark.parametrize("maze", ["u_maze", "medium"])
@pytest.mark.parametrize("style", ["sparse", "dense", "uniform", "unique"])
@pytest.mark.parametrize("mode", ["world", "unicycle"])
@pytest.mark.parametrize("radius,back", [(0.1, 0.0), (0.25, 0.2)])
def test_ego_group_variants(monkeypatch, tmp_path, maze, style, mode, radius, back):
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    group = "point_maze_medium_ego" if maze == "medium" else "point_maze_ego"
    collection_maze = "medium" if maze == "medium" else "umaze"
    root = f"{tmp_path}/point_maze_ego_{collection_maze}_{style}"
    overrides = [
        f"env={group}",
        f"dataset={group}",
        f"env.kwargs.wall_style={style}",
        f"env.kwargs.action_mode={mode}",
        f"env.kwargs.agent_radius={radius}",
        f"env.kwargs.ego_cam_back={back}",
    ]
    train = make_cfg("train_point_maze_ego", overrides)
    plan = make_cfg("plan_point_maze_ego", [*overrides, "ckpt_path=dummy"])
    for cfg in (train, plan):
        assert cfg.env.kwargs.maze == maze
        assert cfg.env.kwargs.view == "egocentric"
        assert cfg.env.kwargs.wall_style == style
        assert cfg.env.kwargs.action_mode == mode
        assert cfg.env.kwargs.agent_radius == radius
        assert cfg.env.kwargs.ego_cam_back == back
        assert cfg.env.kwargs.ego_fovy == 120
        assert cfg.env.kwargs.ego_cam_height == 0.3
        assert cfg.env.kwargs.n_landmarks is None
        assert cfg.dataset.normalize_action is False
        assert cfg.dataset.data_path == root
    assert train.frameskip == 1
    assert plan.frameskip == 5
    assert plan.task_source == "pointmaze_recorded"
    assert plan.goal_H == plan.planner.horizon_env_steps == 50
    assert train.dataset._target_.endswith("load_point_maze_ego_train_val")
    assert plan.dataset._target_.endswith("load_point_maze_ego_planning")
    baseline = make_cfg("train_point_maze_ego")
    for key in ("model", "training"):
        assert OmegaConf.to_container(train[key]) == OmegaConf.to_container(baseline[key])


@pytest.mark.parametrize(
    "group,maze", [("point_maze_ego", "umaze"), ("point_maze_medium_ego", "medium")]
)
@pytest.mark.parametrize("root", ["train", "plan"])
def test_groups_compose_on_main_roots(monkeypatch, tmp_path, group, maze, root):
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    cfg = make_cfg(root, [f"env={group}", f"dataset={group}"])
    assert cfg.env.kwargs.max_turn == pytest.approx(0.3141592653589793)
    assert cfg.env.kwargs.agent_radius == 0.25
    assert cfg.env.kwargs.ego_cam_back == 0.10
    assert cfg.env.kwargs.action_mode == "unicycle"
    assert cfg.env.kwargs.forward_only is False
    assert cfg.env.kwargs.wall_style == "unique"
    assert cfg.dataset.data_path == f"{tmp_path}/point_maze_ego_{maze}_unique"
    assert cfg.dataset.transform.img_size == 224


def test_examples_only_use_main_training_keys_and_resolvable_targets():
    package = files("jepa_agent")
    schema = OmegaConf.create(package.joinpath("configs/training/default.yaml").read_text())
    env_tree = ast.parse(package.joinpath("envs/pointmaze/wrapper.py").read_text())
    env_class = next(node for node in env_tree.body if isinstance(node, ast.ClassDef))
    init = next(
        node
        for node in env_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    params = {arg.arg for arg in [*init.args.args, *init.args.kwonlyargs]}
    for name in ("train_point_maze_ego", "plan_point_maze_ego"):
        cfg = make_cfg(name)
        if name.startswith("train"):
            assert set(cfg.training) <= set(schema)
        assert set(cfg.env.kwargs) <= params
        module, function = cfg.dataset._target_.rsplit(".", 1)
        path = module.removeprefix("jepa_agent.").replace(".", "/")
        if not package.joinpath(path + ".py").is_file():
            # A package: follow its __init__'s re-export, eager or under
            # TYPE_CHECKING for a lazy one, to the defining module.
            exports = ast.parse(package.joinpath(path, "__init__.py").read_text())
            module = next(
                node.module
                for node in ast.walk(exports)
                if isinstance(node, ast.ImportFrom)
                and node.module is not None
                and any(alias.name == function for alias in node.names)
            )
            path = module.removeprefix("jepa_agent.").replace(".", "/")
        tree = ast.parse(package.joinpath(path + ".py").read_text())
        assert any(
            isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body
        )


def test_recorded_distance_composes_without_plus_override():
    cfg = make_cfg("plan", ["task_source=pointmaze_recorded", "min_goal_distance=6.0"])
    assert cfg.min_goal_distance == 6.0
    assert make_cfg("plan").min_goal_distance == 0.0
    assert make_cfg("plan_point_maze_ego").min_goal_distance == 4.0

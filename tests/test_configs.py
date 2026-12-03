from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir, initialize_config_module


def test_root_config_composes_from_installed_package() -> None:
    # pkg:// composition is the guarantee that entry points never require
    # running from the repo root.
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config")
    assert cfg.seed == 0
    assert cfg.wandb.entity == "nyu-mengye-group"
    assert cfg.wandb.mode == "disabled"


@pytest.mark.parametrize(
    ("project", "name", "extra"),
    [
        (None, "train", []),
        (None, "train", ["training=lewm"]),
        (None, "train_tdmpc2", []),
        (None, "train_decoder", []),
        (None, "train_point_maze_ego", []),
        ("adajepa", "train", []),
        ("lewm", "train", []),
        ("tdmpc2", "train", []),
        ("tdmpc2", "train_decoder", []),
        ("temporal-straightening", "train", []),
        ("temporal-straightening", "train_decoder", []),
        ("svreg", "paper/pusht/slow_svreg", []),
    ],
)
def test_training_seed_follows_top_level_seed(project, name, extra):
    context = (
        initialize_config_module(config_module="jepa_agent.configs", version_base="1.3")
        if project is None
        else initialize_config_dir(
            config_dir=str(Path(__file__).parents[1] / "projects" / project / "configs"),
            version_base="1.3",
        )
    )
    with context:
        cfg = compose(config_name=name, overrides=[*extra, "seed=3"])
        assert cfg.training.seed == 3
        cfg = compose(config_name=name, overrides=[*extra, "seed=3", "training.seed=7"])
        assert cfg.training.seed == 7

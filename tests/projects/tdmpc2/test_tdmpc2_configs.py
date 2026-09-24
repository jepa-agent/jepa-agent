"""The TD-MPC2 project configs compose on top of the packaged tree via
hydra.searchpath — compose-only, no torch needed."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "tdmpc2" / "configs"


def make_cfg(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def test_train_config_composes():
    cfg = make_cfg("train")
    assert cfg.model.encoder.trunk._target_.endswith("Conv512Trunk")
    assert cfg.model.encoder.direct is True
    assert cfg.model.predictor._target_.endswith("MLPPredictor")
    assert cfg.training.reward == "sparse"
    assert cfg.wandb.project == "tdmpc2"


def test_plan_config_composes():
    cfg = make_cfg("plan", ["ckpt_path=/tmp/x.pt"])
    assert cfg.planner._target_.endswith("MPPIPlanner")
    assert cfg.planner.horizon_env_steps == 15
    assert cfg.agent.n_taken_env_steps == 5
    assert cfg.decode_for_viz is False
    assert cfg.wandb.project == "tdmpc2-plan"


def test_train_decoder_config_composes():
    cfg = make_cfg("train_decoder", ["ckpt_path=/tmp/x.pt"])
    assert cfg.decoder._target_.endswith("TransposedConvDecoder")
    assert list(cfg.objective.losses) == ["recon_mse", "pred_recon_mse"]
    assert cfg.training.epochs == 10
    assert cfg.wandb.project == "tdmpc2"


@pytest.mark.parametrize("name", ["train", "plan", "train_decoder"])
def test_project_configs_declare_searchpath(name):
    text = (CONFIG_DIR / f"{name}.yaml").read_text()
    assert "pkg://jepa_agent.configs" in text
    assert "chdir: true" in text


def test_dino_encoder_option_composes():
    cfg = make_cfg("train", ["tdmpc2/encoder@model.encoder=dino"])
    assert cfg.model.encoder._target_.endswith("TDMPC2Encoder")
    backbone = cfg.model.encoder.trunk
    assert backbone._target_.endswith("ProjectedDinoV2Encoder")
    assert backbone.projector._target_.endswith("ChannelProjector")
    assert backbone.projector.conv_layers[-1].out_dim == 8

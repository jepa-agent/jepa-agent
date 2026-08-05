"""Composition tests for the model config groups (no torch needed)."""

import pytest
from hydra import compose, initialize_config_module

ENCODERS = [
    "dino",
    "dino_cls",
    "dino_global",
    "dino_channel",
    "resnet18",
    "small_resnet",
    "resnet_spatial",
    "small_resnet_gem",
    "dummy",
]


def compose_model(overrides: list[str]):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name="config", overrides=["+model=world_model", *overrides])


def test_default_model_group():
    cfg = compose_model([])
    assert cfg.model.encoder._target_.endswith("DinoV2Encoder")
    assert cfg.model.predictor._target_.endswith("ViTPredictor")
    assert cfg.model.decoder._target_.endswith("VQVAE")
    assert cfg.model.conditioning._target_.endswith("FeatureConcat")
    assert cfg.model.target._target_.endswith("StopGradTarget")
    assert cfg.model.regularizers == {}
    assert cfg.model.image_size == 224


@pytest.mark.parametrize("encoder", ENCODERS)
def test_every_encoder_option_composes(encoder):
    cfg = compose_model([f"model/encoder={encoder}"])
    assert cfg.model.encoder._target_.startswith("jepa_agent.models.encoders.")


def test_projector_interpolations_resolve():
    cfg = compose_model(["model/encoder=dino_channel"])
    assert cfg.model.encoder.projector_config.out_dim == 8
    assert cfg.model.encoder.projector_config.conv_layers[0].out_dim == 192


def test_predictor_and_decoder_none():
    cfg = compose_model(["model/predictor=none", "model/decoder=none"])
    assert cfg.model.predictor is None
    assert cfg.model.decoder is None


def test_proprio_ablation():
    cfg = compose_model(["model/proprio_encoder=none"])
    assert cfg.model.proprio_encoder is None


def test_conditioning_and_target_swaps():
    cfg = compose_model(["model/conditioning=token_concat", "model/target=online"])
    assert cfg.model.conditioning._target_.endswith("TokenConcat")
    assert cfg.model.target._target_.endswith("OnlineTarget")


def test_regularizer_dict_composition():
    cfg = compose_model(
        [
            "+model/regularizer@model.regularizers.vicreg=vicreg",
            "+model/regularizer@model.regularizers.curvature=curvature",
            "model.regularizers.vicreg.std_coeff=5.0",
        ]
    )
    assert set(cfg.model.regularizers) == {"vicreg", "curvature"}
    assert cfg.model.regularizers.vicreg.std_coeff == 5.0
    assert cfg.model.regularizers.curvature.mode == "cos"

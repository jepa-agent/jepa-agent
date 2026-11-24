"""Composition tests for the model config groups (no torch needed)."""

import pytest
from hydra import compose, initialize_config_module

ENCODERS = [
    "dino",
    "dino_cls",
    "dino_global",
    "dino_channel",
    "dino_2view",
    "dino_2view_pool2",
    "resnet18",
    "small_resnet",
    "resnet_spatial",
    "small_resnet_gem",
    "vit_tiny",
]


def compose_model(overrides: list[str]):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name="config", overrides=["+model=jepa_wm", *overrides])


def test_default_model_group():
    cfg = compose_model([])
    assert cfg.model.encoder._target_.endswith("DinoV2Encoder")
    assert cfg.model.encoder.image_size == 224
    assert cfg.model.predictor._target_.endswith("ViTPredictor")
    assert cfg.model.predictor.num_hist == 3 and cfg.model.predictor.num_pred == 1
    assert cfg.model.fusion == "broadcast" and cfg.model.predictor.fusion == "broadcast"
    assert list(cfg.model.heads) == ["decoder"]
    assert cfg.model.heads.decoder._target_.endswith("VQVAEDecoder")
    assert cfg.model.heads.decoder.trainable is True
    # stop-grad-only anticollapse by default: pred_mse(stop-grad) + detached reconstruction
    losses = cfg.model.objective.losses
    assert list(losses) == ["pred_mse", "recon_mse", "pred_recon_mse"]
    assert losses.pred_mse.target == "stop-grad" and losses.pred_mse.weight == 1.0
    assert losses.recon_mse.detach is True and losses.pred_recon_mse.weight == 0.0
    assert cfg.model.image_size == 224


@pytest.mark.parametrize("encoder", ENCODERS)
def test_every_encoder_option_composes(encoder):
    cfg = compose_model([f"model/encoder={encoder}"])
    assert cfg.model.encoder._target_.startswith("jepa_agent.models.encoders.")
    assert not any(key.startswith("agg") for key in cfg.model.encoder)


def test_projector_interpolations_resolve():
    cfg = compose_model(["model/encoder=dino_channel"])
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector.out_dim == 8
    assert cfg.model.encoder.projector.conv_layers[0].out_dim == 192


def test_no_decoder_recipe():
    cfg = compose_model(["model/head@model.heads.decoder=none", "model/objective=latent"])
    assert not cfg.model.heads.decoder  # empty node, skipped by the factory
    assert list(cfg.model.objective.losses) == ["pred_mse"]


def test_two_view_model_drops_the_decoder():
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+model=jepa_wm_2view"])
    assert cfg.model.encoder._target_.endswith("ConcatEncoder")
    assert cfg.model.encoder.encoder._target_.endswith("GridPool")
    assert not cfg.model.heads.decoder  # the pixel decoders read one square grid
    assert cfg.model.proprio_encoder is None
    assert list(cfg.model.objective.losses) == ["pred_mse"]


def test_proprio_ablation():
    cfg = compose_model(["model/proprio_encoder=none"])
    assert cfg.model.proprio_encoder is None


def test_fusion_knob_reaches_the_predictor():
    cfg = compose_model(["model.fusion=token"])
    assert cfg.model.predictor.fusion == "token"


def test_online_target_is_one_key():
    cfg = compose_model(["model.objective.losses.pred_mse.target=online"])
    assert cfg.model.objective.losses.pred_mse.target == "online"


def test_loss_and_head_composition():
    cfg = compose_model(
        [
            "+model/loss@model.objective.losses.var=var",
            "+model/loss@model.objective.losses.covar=covar",
            "+model/loss@model.objective.losses.curv=curv",
            "+model/head@model.heads.agg=mlp_pool",
            "model.objective.losses.var.weight=5.0",
            "model.objective.losses.curv.head=agg",
        ]
    )
    losses = cfg.model.objective.losses
    assert set(losses) == {"pred_mse", "recon_mse", "pred_recon_mse", "var", "covar", "curv"}
    assert losses.var.weight == 5.0 and losses.covar.weight == 1.0
    assert losses.curv.head == "agg" and losses.curv.weight == 0.01
    assert set(cfg.model.heads) == {"decoder", "agg"}
    assert cfg.model.heads.agg._target_.endswith("MLPPoolHead")
    assert cfg.model.heads.agg.num_tokens == 196 and cfg.model.heads.agg.in_dim == 384


def test_sigreg_composes_with_its_hyperparameters():
    cfg = compose_model(["+model/loss@model.objective.losses.sigreg=sigreg"])
    term = cfg.model.objective.losses.sigreg
    assert term._target_.endswith("SigReg")
    assert (term.num_slices, term.num_points, term.t_max) == (256, 17, 3.0)
    assert term.slice_seed == 0 and term.width_scaled is False and term.weight == 1.0


@pytest.mark.parametrize(
    "head", ["vqvae", "transposed_conv", "avg_pool", "flatten_pool", "mlp_pool"]
)
def test_every_head_option_composes(head):
    cfg = compose_model([f"+model/head@model.heads.extra={head}"])
    assert cfg.model.heads.extra._target_.startswith("jepa_agent.models.")
    assert cfg.model.heads.extra.trainable is True


def test_curv_pooled_recipe_names_the_head_once():
    """The pooled-curvature recipe registers the head and names it in the term
    from one file, so the two cannot drift apart."""
    cfg = compose_model(["+model/loss=curv_pooled", "model/encoder=dino_channel"])
    curv = cfg.model.objective.losses.curv
    assert curv.head in cfg.model.heads
    assert cfg.model.heads[curv.head]._target_.endswith("MLPPoolHead")
    assert cfg.model.heads[curv.head].in_dim == 8  # follows the encoder's token width

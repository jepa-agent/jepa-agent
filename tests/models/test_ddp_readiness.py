"""Every trainable parameter receives a gradient, on every shipped recipe.

DDP with ``find_unused_parameters=False``, the trainer's default, refuses a module
in which a parameter with ``requires_grad`` never receives a gradient: training
fails at the second iteration, and the parameters sharing a bucket with it are
not even synchronized in the first. Recipes that need downloads run on offline
stand-ins: a conv smoke encoder, or the real DINO classes on a stubbed backbone.
"""

import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402
from training_helpers import stub_dino_hub  # noqa: E402

from jepa_agent.models.build import build_jepa_wm  # noqa: E402

TINY_PREDICTOR = [
    "model.predictor.num_hist=2",
    "model.predictor.num_pred=1",
    "model.predictor.depth=1",
    "model.predictor.heads=2",
    "model.predictor.mlp_dim=16",
    "model.action_emb_dim=4",
    "model.proprio_emb_dim=3",
]
SMOKE = ["model.image_size=32", *TINY_PREDICTOR]  # SmokeEncoder / SmokeDecoder stand-ins
# real DINO classes on the stubbed backbone; the VQVAE decoder always emits 224px frames
SLIM_VQVAE = [
    "model.heads.decoder.channel=16",
    "model.heads.decoder.n_res_block=1",
    "model.heads.decoder.n_res_channel=8",
]
DINO = ["model.image_size=224", *TINY_PREDICTOR]
NO_DECODER = ["model/head@model.heads.decoder=none", "model/objective=latent"]
# LeWM at a small geometry; the from-scratch ViT needs no hub stub
LEWM = [
    "model=lewm",
    "model.image_size=56",
    "+model.encoder.width=64",
    "+model.encoder.depth=2",
    "+model.encoder.heads=4",
    "+model.encoder.proj_hidden_dim=32",
    "+model.encoder.emb_dim=16",
    "model.action_emb_dim=16",
    "model.predictor.depth=2",
    "model.predictor.heads=4",
    "model.predictor.dim_head=8",
    "model.predictor.mlp_dim=32",
    "+model.predictor.proj_hidden_dim=32",
]
CURV = ["+model/loss@model.objective.losses.curv=curv"]
POOLED = ["+model/loss=curv_pooled", "model.heads.agg.num_tokens=4", "model.heads.agg.in_dim=8"]
TCONV = ["model/head@model.heads.decoder=transposed_conv"]

RECIPES = {
    "jepa": (SMOKE, True),
    "latent": ([*SMOKE, *NO_DECODER], True),
    "curv": ([*SMOKE, *CURV], True),
    "curv_pooled": ([*SMOKE, *CURV, *POOLED], True),
    "token_fusion": (
        [*SMOKE, "model.fusion=token", "model.proprio_emb_dim=8", "model.action_emb_dim=8"],
        True,
    ),
    "no_proprio": ([*SMOKE, "model/proprio_encoder=none"], True),
    "online_vicreg": (
        [
            *SMOKE,
            *NO_DECODER,
            "model.objective.losses.pred_mse.target=online",
            "+model/loss@model.objective.losses.var=var",
            "+model/loss@model.objective.losses.covar=covar",
        ],
        True,
    ),
    "sigreg": ([*SMOKE, "+model/loss@model.objective.losses.sigreg=sigreg"], True),
    "svreg": ([*SMOKE, "model/objective=svreg", "model/head@model.heads.decoder=none"], True),
    "slow_svreg": (
        [
            *SMOKE,
            "model.image_size=224",
            "model/encoder=small_resnet",
            "model.encoder.dim=16",
            "model/proprio_encoder=none",
            "model/objective=slow_svreg",
            "model/predictor=vit_gated",
            "model/head@model.heads.decoder=none",
        ],
        False,
    ),
    "vicreg": ([*SMOKE, "model/objective=vicreg", "model/head@model.heads.decoder=none"], True),
    "lewm": (LEWM, False),
    "frozen_decoder_attached": (
        [
            *SMOKE,
            "model.heads.decoder.trainable=false",
            "model.objective.losses.recon_mse.detach=false",
        ],
        True,
    ),
    "frozen_visual": ([*SMOKE, "model.train_encoder=false"], True),
    "frozen_tokenizers": ([*SMOKE, "model.train_action_encoder=false"], True),
    "dino_vqvae": ([*DINO, *SLIM_VQVAE], False),
    "dino_channel_vqvae": ([*DINO, *SLIM_VQVAE, "model/encoder=dino_channel"], False),
    "dino_channel_batchnorm": (
        [
            *DINO,
            *SLIM_VQVAE,
            "model/encoder=dino_channel",
            "model.encoder.projector.norm_type=batch",
        ],
        False,
    ),
    "dino_channel_curv_pooled": (
        [*DINO, *SLIM_VQVAE, "model/encoder=dino_channel", *CURV, "+model/loss=curv_pooled"],
        False,
    ),
    "dino_global_vqvae": ([*DINO, *SLIM_VQVAE, "model/encoder=dino_global"], False),
    "dino_global_transposed_conv": ([*DINO, "model/encoder=dino_global", *TCONV], False),
    "dino_cls_transposed_conv": ([*DINO, "model/encoder=dino_cls", *TCONV], False),
}


def make_cfg(overrides, smoke):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=list(overrides))
    if smoke:
        with open_dict(cfg):
            cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
            if cfg.model.get("heads") and cfg.model.heads.get("decoder"):
                cfg.model.heads.decoder = {
                    "_target_": "training_helpers.SmokeDecoder",
                    "trainable": bool(cfg.model.heads.decoder.get("trainable", True)),
                }
    return cfg


def parameters_without_gradient(wm, cfg, batch=2):
    frames = cfg.model.predictor.num_hist + cfg.model.predictor.num_pred
    size = cfg.model.image_size
    obs = {
        "visual": torch.rand(batch, frames, 3, size, size),
        "proprio": torch.randn(batch, frames, 2),
    }
    act = torch.randn(batch, frames, 2) * 0.1
    wm.train()
    wm.zero_grad(set_to_none=True)
    wm(obs, act).loss.backward()
    return [n for n, p in wm.named_parameters() if p.requires_grad and p.grad is None]


@pytest.mark.parametrize("name", list(RECIPES))
def test_every_trainable_parameter_gets_a_gradient(name, monkeypatch):
    overrides, smoke = RECIPES[name]
    if not smoke:
        stub_dino_hub(monkeypatch)
    cfg = make_cfg(overrides, smoke)
    torch.manual_seed(0)
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    assert parameters_without_gradient(wm, cfg) == []


def slow_model():
    overrides, smoke = RECIPES["slow_svreg"]
    cfg = make_cfg(overrides, smoke)
    return build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2), cfg


def test_slow_recipe_optimizer_covers_parameters_and_updates_gate():
    from jepa_agent.training.train_jepa_wm import build_optimizers

    torch.manual_seed(0)
    wm, cfg = slow_model()
    optimizers = build_optimizers(wm, cfg.training)
    parameter_ids = [
        id(p)
        for optimizer in optimizers.values()
        for group in optimizer.param_groups
        for p in group["params"]
    ]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert set(parameter_ids) == {id(p) for p in wm.parameters() if p.requires_grad}
    gate = wm.predictor.skip_gate.detach().clone()
    identity = wm.predictor.skip.weight.detach().clone()
    assert parameters_without_gradient(wm, cfg) == []
    assert wm.predictor.skip_gate.grad.abs().sum() > 0
    for optimizer in optimizers.values():
        optimizer.step()
    assert not torch.equal(wm.predictor.skip_gate, gate)
    assert torch.equal(wm.predictor.skip.weight, identity)
    assert wm.predictor.skip.weight.grad is None


def test_gate_controls_model_prediction_and_planning_rollout():
    torch.manual_seed(0)
    wm, _ = slow_model()
    wm.eval()
    z = torch.randn(2, 1, 1, wm.encoder.emb_dim)
    act = torch.randn(2, 4, 2)
    with torch.no_grad():
        wm.predictor.skip_gate.zero_()
        zero_prediction = wm.predict(z, act[:, :1])
        zero_rollout = wm.rollout_from_z(z, act)
        assert torch.equal(zero_prediction, z)
        assert torch.equal(zero_rollout, z.expand(-1, act.shape[1] + 1, -1, -1))
        wm.predictor.skip_gate.fill_(0.1)
        assert not torch.equal(wm.predict(z, act[:, :1]), zero_prediction)
        assert not torch.equal(wm.rollout_from_z(z, act), zero_rollout)


@pytest.mark.parametrize("layout", ["proprio", "multiple_tokens"])
def test_slow_recipe_rejects_incompatible_latents_at_construction(layout):
    overrides, smoke = RECIPES["slow_svreg"]
    cfg = make_cfg(overrides, smoke)
    with open_dict(cfg):
        if layout == "proprio":
            with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
                cfg.model.proprio_encoder = compose(config_name="train").model.proprio_encoder
        else:
            cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
    with pytest.raises(ValueError, match="slow channels need a single-token visual latent"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)

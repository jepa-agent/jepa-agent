"""Parity with the research recipe and compatibility of the opt-in predictor."""

import pytest

torch = pytest.importorskip("torch")

from einops import rearrange  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from jepa_agent.models.objectives import (  # noqa: E402
    LossContext,
    PredMSE,
    VarianceFloor,
    VarianceFloorConfig,
    variance_floor,
)
from jepa_agent.models.predictors.vit import ViTPredictor, block_causal_mask  # noqa: E402

# References were produced on CPU with Torch 2.13.0 by exporting vicreg.py and
# predictors/vit.py using `git show origin/exp/ctg-slow-svreg:<src path>` at
# 73f74f76abaadd2a7550d2c1ecf5b87910fccc95 to /tmp modules, loaded with
# importlib.util.spec_from_file_location (no imports from the research checkout).
# The inputs/constructor args below were passed unchanged to those modules.
# Floor references use optimizer_step=7, num_slices=128, squared/mean/samples.
# For the legacy predictor reference, export origin/main's vit.py at
# 06cef4c85ade858347525fcf79ed6153243f616e with the same procedure.
FLOOR_REFERENCES = [
    ("torch-std", 0.0, 20260915, "per-dim", 0.3603690266609192, 0.37146803736686707),
    ("torch-std", 0.0, 20260915, "sliced", 0.37100860476493835, 0.38210761547088623),
    ("torch-std", 0.0, 20260909, "sliced", 0.35206279158592224, 0.3631618022918701),
    ("sqrt-var", 1e-4, 20260908, "per-dim", 0.36021357774734497, 0.37131258845329285),
    ("sqrt-var", 1e-4, 20260908, "sliced", 0.3577987551689148, 0.36889776587486267),
]
GATED_REFERENCE = [
    -0.21010150015354156,
    -0.7354339957237244,
    0.0029829535633325577,
    -0.7933923006057739,
    -1.9520992040634155,
    -0.920734703540802,
    -2.2564454078674316,
    0.0878259614109993,
    0.010088253766298294,
    1.5253328084945679,
    1.1328247785568237,
    0.20798005163669586,
    0.26453930139541626,
    0.39166009426116943,
    0.08969540894031525,
    0.7395860552787781,
]
LEGACY_REFERENCE = [
    -0.1624279022216797,
    -0.17920511960983276,
    1.1715168952941895,
    -0.35455071926116943,
    1.1385637521743774,
    -0.5156795382499695,
    -2.3028950691223145,
    -0.04290833696722984,
    -2.098170042037964,
    1.1873066425323486,
    -0.3620334565639496,
    -0.3452188968658447,
    0.18791554868221283,
    -0.6330047845840454,
    -0.06817188113927841,
    1.808475375175476,
]


def context(z, *, optimizer_step=0):
    return LossContext(
        obs={},
        act=torch.zeros(3, 4, 2),
        z=z,
        z_pred=z[:, :-1],
        z_tgt=z[:, 1:],
        heads={},
        split=lambda z: {},
        optimizer_step=optimizer_step,
    )


@pytest.mark.parametrize("std,epsilon,seed,form,plain,slow", FLOOR_REFERENCES)
@pytest.mark.parametrize("with_slow", [False, True])
def test_floor_matches_branch(std, epsilon, seed, form, plain, slow, with_slow):
    torch.manual_seed(123)
    z = (torch.randn(3, 4, 1, 16) * 0.4).requires_grad_()
    cfg = VarianceFloorConfig(
        form=form,
        std=std,
        epsilon=epsilon,
        slice_seed=seed,
        slow_groups=8 if with_slow else 0,
        slow_blocks=1 if with_slow else 0,
        slow_weight=0.01 if with_slow else 0,
    )
    value = variance_floor(z, cfg, optimizer_step=7)
    assert value.item() == pytest.approx(slow if with_slow else plain, abs=1e-7)
    value.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def predictor(**options):
    return ViTPredictor(
        num_hist=2,
        num_pred=1,
        num_tokens=1,
        dim=8,
        action_emb_dim=2,
        depth=1,
        heads=2,
        dim_head=4,
        mlp_dim=12,
        **options,
    ).eval()


def predictor_inputs(**options):
    torch.manual_seed(321)
    model = predictor(**options)
    return model, torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 2)


def test_gated_predictor_matches_branch_and_keeps_fixed_copy():
    model, z, a = predictor_inputs(skip="identity", skip_fixed=True, skip_gate_init=0.1)
    assert torch.equal(model.skip_gate, torch.full((8,), 0.1))
    assert model.skip_gate.requires_grad
    assert torch.equal(model.skip.weight, torch.eye(8))
    assert not model.skip.weight.requires_grad
    torch.testing.assert_close(model(z, a).flatten(), torch.tensor(GATED_REFERENCE))
    model(z, a).square().mean().backward()
    assert model.skip.weight.grad is None
    # Final normalization is bypassed in the residual branch and frozen, so
    # every trainable parameter participates in backward (including under DDP).
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        model.skip_gate.zero_()
    assert torch.equal(model(z, a), z)


def test_identity_copy_can_be_learned():
    model, z, a = predictor_inputs(skip="identity", skip_gate_init=0.1)
    model(z, a).sum().backward()
    assert model.skip.weight.requires_grad and model.skip.weight.grad is not None


def test_disabled_options_preserve_legacy_output_and_rng_bitwise():
    old, z, a = predictor_inputs()
    rng = torch.get_rng_state()
    explicit, z2, a2 = predictor_inputs(skip=None, skip_fixed=False, skip_gate_init=0.0)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(z, z2) and torch.equal(a, a2)
    explicit.load_state_dict(old.state_dict(), strict=True)
    assert not any("skip" in name for name in old.state_dict())
    assert torch.equal(old(z, a), explicit(z, a))
    # The pre-change forward, including the final normalization and latent crop.
    fused = old.fuse(z, a)
    mask = block_causal_mask(old.seq_tokens, z.shape[1], device=z.device)
    x = rearrange(fused, "b t p d -> b (t p) d")
    x = old.dropout(x + old.pos_embedding[:, : x.shape[1]])
    for attention, ff in old.transformer.layers:
        x = attention(x, mask) + x
        x = ff(x) + x
    x = old.transformer.norm(x)
    legacy = rearrange(x, "b (t p) d -> b t p d", t=z.shape[1])[:, :, :1, :8]
    assert torch.equal(old(z, a), legacy)
    torch.testing.assert_close(legacy.flatten(), torch.tensor(LEGACY_REFERENCE))


def test_online_prediction_trains_both_sides():
    z = torch.randn(3, 4, 1, 16)
    ctx = context(z)
    ctx.z_pred = torch.randn_like(ctx.z_pred, requires_grad=True)
    ctx.z_tgt = torch.randn_like(ctx.z_tgt, requires_grad=True)
    PredMSE(target="online")(ctx).backward()
    assert ctx.z_pred.grad.abs().sum() > 0
    assert ctx.z_tgt.grad.abs().sum() > 0


@pytest.mark.parametrize("form", ["per-dim", "sliced"])
def test_constant_slow_channels_add_zero(form):
    z = torch.randn(3, 4, 1, 16)
    z[..., -2:] = torch.randn(3, 1, 1, 2)  # stationary within each sequence
    plain = VarianceFloor(form=form)(context(z))
    slow = VarianceFloor(form=form, slow_groups=8, slow_blocks=1, slow_weight=0.01)
    assert torch.equal(slow(context(z)), plain)
    z[..., -2:] = 0  # zero temporal change and zero population variance
    assert torch.equal(slow(context(z)), VarianceFloor(form=form)(context(z)))


def test_slices_follow_optimizer_step_without_consuming_rng():
    z = torch.randn(3, 4, 1, 16) * 0.4
    loss = VarianceFloor(form="sliced")
    rng = torch.get_rng_state()
    first = loss(context(z, optimizer_step=7))
    assert torch.equal(first, loss(context(z, optimizer_step=7)))
    assert not torch.equal(first, loss(context(z, optimizer_step=8)))
    assert torch.equal(rng, torch.get_rng_state())
    loss.eval()
    assert torch.equal(first, loss(context(z, optimizer_step=7)))


def test_samples_population_pools_tokens_and_frames():
    z = torch.randn(3, 4, 2, 16) * 0.4
    cfg = VarianceFloorConfig()
    assert torch.equal(variance_floor(z, cfg), variance_floor(z.reshape(-1, 16), cfg))


@pytest.mark.parametrize(
    "options",
    [
        {"form": "other"},
        {"std": "other"},
        {"threshold": -1},
        {"epsilon": float("nan")},
        {"std": "sqrt-var", "epsilon": 0.0},
        {"num_slices": 0},
        {"slice_seed": 0.5},
        {"slow_groups": 8},
        {"slow_weight": 0.01},
        {"slow_groups": 1, "slow_blocks": 1, "slow_weight": 0.01},
        {"slow_groups": 8, "slow_blocks": 9, "slow_weight": 0.01},
    ],
)
def test_invalid_floor_options(options):
    with pytest.raises(ValueError):
        VarianceFloorConfig(**options)


@pytest.mark.parametrize("shape", [(0, 16), (1, 16), (2, 1, 1, 16), (2, 3, 2, 16), (2, 3, 1, 15)])
def test_invalid_slow_population(shape):
    cfg = VarianceFloorConfig(slow_groups=8, slow_blocks=1, slow_weight=0.01)
    with pytest.raises(ValueError):
        variance_floor(torch.randn(*shape), cfg)


@pytest.mark.parametrize(
    "options",
    [
        {"skip": "zero"},
        {"skip_fixed": True},
        {"skip_gate_init": 0.1},
        {"skip": "identity", "skip_gate_init": float("nan")},
    ],
)
def test_invalid_predictor_options(options):
    with pytest.raises(ValueError):
        predictor(**options)


@pytest.mark.parametrize("name", ["svreg", "slow_svreg", "vicreg"])
def test_objective_presets_compose_and_instantiate(name):
    overrides = [
        "+model=jepa_wm",
        f"model/objective={name}",
        "model/head@model.heads.decoder=none",
        "model/proprio_encoder=none",
    ]
    if name == "slow_svreg":
        overrides.append("model/predictor=vit_gated")
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=overrides)
    objective = instantiate(cfg.model.objective)
    assert objective.term("pred_mse").target == "online"
    floor = objective.term("variance_floor")
    assert floor.weight == 100
    if name == "vicreg":
        assert floor.config.form == "per-dim"
        assert floor.config.std == "torch-std" and floor.config.epsilon == 0
        assert objective.term("covar").weight == 0.04 * floor.weight
    elif name == "slow_svreg":
        assert floor.config.slow_weight == 0.01
        assert floor.config.slow_groups == 8 and floor.config.slow_blocks == 1
        assert cfg.model.predictor.skip_fixed and cfg.model.predictor.skip_gate_init == 0.1
    z = torch.randn(3, 4, 1, 16, requires_grad=True)
    objective(context(z))["loss"].backward()
    assert torch.isfinite(z.grad).all()


def test_single_loss_config_composes():
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                "+model/loss@model.objective.losses.variance_floor=variance_floor",
            ],
        )
    assert isinstance(instantiate(cfg.model.objective.losses.variance_floor), VarianceFloor)


@pytest.mark.parametrize("name", ["svreg", "slow_svreg", "vicreg", "latent"])
def test_checkpoint_and_rollout_round_trip(name, tmp_path):
    from omegaconf import open_dict

    from jepa_agent.models.build import build_jepa_wm
    from jepa_agent.models.checkpoint import load_model, save_checkpoint

    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                f"model/objective={name}",
                "model/head@model.heads.decoder=none",
                "model/proprio_encoder=none",
                "model/predictor=vit_gated" if name == "slow_svreg" else "model/predictor=vit",
                "model.predictor.depth=1",
                "model.predictor.heads=2",
                "model.predictor.mlp_dim=16",
                "model.predictor.dropout=0",
                "model.predictor.num_hist=2",
            ],
        )
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeVectorEncoder", "emb_dim": 16}
    model = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=0).eval()
    obs, act = {"visual": torch.randn(3, 3, 16)}, torch.randn(3, 3, 2)
    out = model(obs, act, optimizer_step=7)
    if name != "latent":
        term = model.objective.term("variance_floor")
        assert isinstance(term, VarianceFloor)
        expected = variance_floor(out.z, term.config, optimizer_step=7)
        assert torch.equal(out.logs["variance_floor"], expected)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, model, config=cfg.model, action_dim=2, proprio_dim=0)
    reloaded, _ = load_model(ckpt)
    reloaded.eval()
    assert torch.equal(out.loss, reloaded(obs, act, optimizer_step=7).loss)
    z = model.encode(obs)[:, :1]
    assert torch.equal(model.rollout_from_z(z, act), reloaded.rollout_from_z(z, act))
    if name == "slow_svreg":
        assert isinstance(reloaded.predictor, ViTPredictor)
        assert isinstance(reloaded.predictor.skip, torch.nn.Linear)
        assert not reloaded.predictor.skip.weight.requires_grad
        assert reloaded.predictor.skip_gate.requires_grad


def test_slow_term_itself_trains_only_slow_channels():
    torch.manual_seed(123)
    z = (torch.randn(3, 4, 1, 16) * 0.0004).requires_grad_()
    # A zero threshold disables the nonnegative std hinge. Every gradient
    # therefore comes from the normalized temporal difference term itself.
    value = variance_floor(
        z,
        VarianceFloorConfig(threshold=0, slow_groups=8, slow_blocks=1, slow_weight=0.01),
    )
    # Exported branch module, same input/config: this small variance makes
    # the reference sensitive to the placement of the denominator's epsilon.
    assert value.item() == pytest.approx(0.0050374423153698444, abs=1e-9)
    value.backward()
    assert torch.equal(z.grad[..., :-2], torch.zeros_like(z.grad[..., :-2]))
    assert torch.isfinite(z.grad[..., -2:]).all()
    assert z.grad[..., -2:].abs().sum() > 0

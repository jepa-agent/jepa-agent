"""TD-MPC2 model: discrete-regression math, SimNorm latent, head shapes, EMA
targets, and the world-model consumer surface."""

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models import Modality, WorldModel  # noqa: E402
from jepa_agent.models.predictors import MLPPredictor  # noqa: E402
from jepa_agent.models.tdmpc2 import (  # noqa: E402
    TDMPC2,
    ConvTrunk,
    SimNorm,
    TDMPC2Encoder,
    build_tdmpc2,
    expected_value,
    soft_ce,
    symexp,
    symlog,
    two_hot,
)

IMG, ACT, PROPRIO, LATENT = 64, 4, 2, 16
BINS, VMIN, VMAX = 11, -5.0, 5.0


def make_model(**overrides):
    encoder = TDMPC2Encoder(
        latent_dim=LATENT, trunk=ConvTrunk(image_size=IMG, num_channels=8), enc_dim=24
    )
    predictor = MLPPredictor(
        num_tokens=1, dim=LATENT, action_emb_dim=ACT, mlp_dim=24, out_act=SimNorm(8)
    )
    kwargs: dict = dict(
        action_dim=ACT,
        latent_dim=LATENT,
        mlp_dim=24,
        num_bins=BINS,
        vmin=VMIN,
        vmax=VMAX,
        num_q=3,
    )
    kwargs.update(overrides)
    return TDMPC2(encoder, predictor, **kwargs)


def make_obs(b=2, t=3):
    return {
        "visual": torch.rand(b, t, 3, IMG, IMG),
        "proprio": torch.randn(b, t, PROPRIO),
    }


def test_symlog_symexp_inverse():
    x = torch.tensor([-100.0, -1.0, 0.0, 0.5, 42.0])
    assert torch.allclose(symexp(symlog(x)), x, atol=1e-4)


def test_two_hot_expected_value_roundtrip():
    values = torch.tensor([0.0, 1.0, -3.0, 40.0])
    logits = torch.log(two_hot(values, BINS, VMIN, VMAX) + 1e-8)  # sharp distribution
    recovered = expected_value(logits, BINS, VMIN, VMAX)
    assert torch.allclose(recovered, values, rtol=1e-2, atol=1e-2)


def test_two_hot_is_a_distribution():
    target = two_hot(torch.tensor([0.7]), BINS, VMIN, VMAX)
    assert torch.allclose(target.sum(-1), torch.ones(1))
    assert (target >= 0).all()
    assert (target > 0).sum() <= 2  # at most two active bins


def test_soft_ce_minimized_at_target():
    value = torch.tensor([1.5])
    good = torch.log(two_hot(value, BINS, VMIN, VMAX) + 1e-8)
    bad = torch.log(two_hot(torch.tensor([-1.5]), BINS, VMIN, VMAX) + 1e-8)
    assert soft_ce(good, value, BINS, VMIN, VMAX) < soft_ce(bad, value, BINS, VMIN, VMAX)


def test_simnorm_groups_are_simplices():
    x = torch.randn(5, 16)
    out = SimNorm(dim=8)(x)
    assert out.shape == x.shape
    groups = out.view(5, 2, 8)
    assert torch.allclose(groups.sum(-1), torch.ones(5, 2))


def test_encode_and_heads_shapes():
    torch.manual_seed(0)
    model = make_model().eval()
    obs = make_obs(b=2, t=3)
    assert model.encode(obs).shape == (2, 3, 1, LATENT)  # one SimNorm token per frame
    z_seq = model.encode(obs).flatten(2)
    assert z_seq.shape == (2, 3, LATENT)
    # SimNorm latent: groups sum to 1
    assert torch.allclose(z_seq.view(2, 3, -1, 8).sum(-1), torch.ones(2, 3, 2))

    z, zg = z_seq[:, 0], z_seq[:, -1]
    a = torch.randn(2, ACT)
    assert model.next(z, a).shape == (2, LATENT)
    assert model.reward_value(z, a, zg).shape == (2,)
    assert model.q_value(z, a, zg).shape == (2,)
    assert model.q_value(z, a, zg, target=True, reduce="mean").shape == (2,)
    assert model.q_logits(z, a, zg).shape == (3, 2, BINS)


def test_pi_respects_action_bound():
    torch.manual_seed(0)
    model = make_model(action_bound=2.5).eval()
    obs = make_obs(b=4, t=1)
    z = model.encode(obs).flatten(2)[:, 0]
    action, info = model.pi(z, z)
    assert action.shape == (4, ACT) and info["mean"].shape == (4, ACT)
    assert action.abs().max() <= 2.5 and info["mean"].abs().max() <= 2.5
    assert torch.isfinite(info["log_prob"]).all()
    assert torch.isfinite(info["scaled_entropy"]).all()


def test_soft_update_moves_targets():
    torch.manual_seed(0)
    model = make_model(tau=0.5)
    for p in model.qs.parameters():
        p.data.add_(1.0)
    before = [t.clone() for t in model.target_qs.parameters()]
    model.soft_update_target()
    after = list(model.target_qs.parameters())
    assert all(not torch.equal(a, b) for a, b in zip(after, before, strict=True))
    assert all(not p.requires_grad for p in model.target_qs.parameters())


def test_world_model_consumer_surface():
    torch.manual_seed(0)
    model = make_model().eval()
    model.encoder.trunk.aug.pad = 0  # deterministic encodes for the equality checks below
    assert issubclass(TDMPC2, WorldModel)
    obs = make_obs(b=2, t=2)
    z = model.encode(obs)
    assert z.shape == (2, 2, 1, LATENT)
    # one fused stream, one token of latent_dim: the visual view is the latent itself
    assert model.encoder.emb_dim == LATENT and model.encoder.num_tokens == 1
    assert list(model.encoder.split(z)) == [Modality.VISUAL]
    assert torch.equal(model.encoder.split(z)[Modality.VISUAL], z)

    actions = torch.randn(2, 5, ACT)
    zs = model.rollout(obs, actions)
    assert zs.shape == (2, 6, 1, LATENT)
    # the seed latents come first; the first prediction steps the last seed under its action
    assert torch.equal(zs[:, :2], z)
    assert torch.allclose(zs[:, 2, 0], model.next(z[:, 1, 0], actions[:, 1]))
    assert "decoder" not in model.heads and model.num_hist == 1
    with pytest.raises(KeyError, match="no head 'decoder'"):
        model.decode(zs)


def test_decode_with_single_token_decoder():
    """An attached decoder head turns latents (B, T, L) into frames (B, T, 3, H, W),
    unclamped like every decoder head; the decoder never enters the planning path."""
    from jepa_agent.models import TransposedConvDecoder

    torch.manual_seed(0)
    decoder = TransposedConvDecoder(observation_shape=(3, IMG, IMG), emb_dim=LATENT, depth=4)
    model = make_model(heads={"decoder": decoder}).eval()
    obs = make_obs(b=2, t=2)
    decoded = model.decode(model.rollout(obs, torch.randn(2, 3, ACT)))
    assert decoded.shape == (2, 4, 3, IMG, IMG)
    z = model.rollout(obs, torch.zeros(2, 3, ACT))
    assert torch.equal(model.decode(z), model.heads["decoder"](model.encoder.split(z)))


def test_predictor_is_a_one_step_mlp():
    """The predictor is a per-step MLP over the one-token latent with raw actions:
    next is predict on one frame, so the shared planners drive the same map."""
    from jepa_agent.models import Predictor

    torch.manual_seed(0)
    model = make_model().eval()
    assert isinstance(model.predictor, Predictor)
    assert model.predictor.num_hist == 1 and model.predictor.num_pred == 1
    z = model.encode(make_obs(b=2, t=3))
    act = torch.randn(2, 3, ACT)
    assert model.action_encoder(act).shape == (2, 3, 1, ACT)
    z_next = model.predict(z, act)
    assert z_next.shape == (2, 3, 1, LATENT)
    flat = z.flatten(2)
    for t in range(3):
        assert torch.allclose(z_next[:, t, 0], model.next(flat[:, t], act[:, t]))


def test_shift_aug_stays_on_in_eval_mode():
    """As in the original, the random shift is part of the encoder when acting
    too: two eval-mode encodings of one frame differ; ``pad=0`` is the identity."""
    torch.manual_seed(0)
    model = make_model().eval()
    obs = make_obs(b=1, t=1)
    assert not torch.equal(model.encode(obs), model.encode(obs))
    model.encoder.trunk.aug.pad = 0
    assert torch.equal(model.encode(obs), model.encode(obs))


def test_conv_trunk_sees_the_original_pixel_range():
    """Frames arrive in the shared transform's [-1, 1]; the convs get the
    original's [-0.5, 0.5] (``x / 255 - 0.5`` on uint8 frames)."""
    trunk = ConvTrunk(image_size=IMG, num_channels=8, shift_pad=0)
    seen = []
    handle = trunk.conv.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    trunk(torch.full((1, 1, 3, IMG, IMG), -1.0))
    trunk(torch.full((1, 1, 3, IMG, IMG), 1.0))
    handle.remove()
    assert torch.equal(seen[0], torch.full_like(seen[0], -0.5))
    assert torch.equal(seen[1], torch.full_like(seen[1], 0.5))


def test_build_from_config():
    """The builder instantiates the swappable encoder/dynamics nodes with the
    derived dims injected; component configs carry only their own knobs."""
    model = build_tdmpc2(
        {
            "image_size": IMG,
            "latent_dim": LATENT,
            "simnorm_dim": 8,
            "mlp_dim": 24,
            "num_bins": BINS,
            "vmin": VMIN,
            "vmax": VMAX,
            "num_q": 3,
            "name": "tdmpc2",
            "encoder": {
                "_target_": "jepa_agent.models.tdmpc2.TDMPC2Encoder",
                "enc_dim": 24,
                "trunk": {
                    "_target_": "jepa_agent.models.tdmpc2.ConvTrunk",
                    "image_size": IMG,
                    "num_channels": 8,
                },
            },
            "predictor": {
                "_target_": "jepa_agent.models.predictors.MLPPredictor",
                "mlp_dim": 24,
                "out_act": {"_target_": "jepa_agent.models.tdmpc2.SimNorm", "dim": 8},
            },
        },
        action_dim=ACT,
        proprio_dim=PROPRIO,
    )
    assert isinstance(model, TDMPC2)
    assert isinstance(model.encoder, TDMPC2Encoder)
    assert isinstance(model.encoder.trunk, ConvTrunk)
    assert isinstance(model.predictor, MLPPredictor)
    assert model.action_dim == ACT
    assert model.encode(make_obs(1, 1)).shape == (1, 1, 1, LATENT)


def config_with_decoder(decoder):
    return {
        "image_size": IMG,
        "latent_dim": LATENT,
        "mlp_dim": 24,
        "num_bins": BINS,
        "num_q": 3,
        "encoder": {
            "_target_": "jepa_agent.models.tdmpc2.TDMPC2Encoder",
            "enc_dim": 24,
            "trunk": {
                "_target_": "jepa_agent.models.tdmpc2.ConvTrunk",
                "image_size": IMG,
                "num_channels": 8,
            },
        },
        "predictor": {
            "_target_": "jepa_agent.models.predictors.MLPPredictor",
            "mlp_dim": 24,
            "out_act": {"_target_": "jepa_agent.models.tdmpc2.SimNorm", "dim": 8},
        },
        "heads": {"decoder": decoder},
    }


def test_build_from_config_with_decoder_node():
    """Heads come from the `heads` node through the shared head factory, which
    sizes a decoder from the encoder's emb_dim (= latent_dim)."""
    from jepa_agent.models import TransposedConvDecoder

    decoder = {
        "_target_": "jepa_agent.models.TransposedConvDecoder",
        "observation_shape": [3, IMG, IMG],
        "depth": 4,
    }
    model = build_tdmpc2(config_with_decoder(decoder), action_dim=ACT, proprio_dim=PROPRIO)
    assert isinstance(model.heads["decoder"], TransposedConvDecoder)
    assert model.heads["decoder"].emb_dim == LATENT
    z = model.eval().rollout(make_obs(1, 1), torch.randn(1, 2, ACT))
    assert model.decode(z).shape == (1, 3, 3, IMG, IMG)


def test_build_checks_the_decoder_reads_the_latent():
    """The factory's decoder checks run when a probe checkpoint reloads, as when the
    probe fitted it: a grid decoder on the one-token latent is refused at build."""
    decoder = {"_target_": "training_helpers.SmokeDecoder"}
    with pytest.raises(ValueError, match="SmokeDecoder reads a 2x2 token grid, got 1"):
        build_tdmpc2(config_with_decoder(decoder), action_dim=ACT, proprio_dim=PROPRIO)


def test_encoder_over_a_jepa_trunk():
    """TDMPC2Encoder takes any repo Encoder as its trunk, flattens its tokens, and
    emits one SimNorm token per frame; the trunk's declared geometry sizes it."""
    from jepa_agent.models import Encoder

    class StubTrunk(Encoder):
        """A 16-token, 8-wide grid per frame from (b, t, 3, H, W)."""

        def __init__(self):
            super().__init__()
            self.emb_dim = 8
            self.num_tokens = 16

        def forward(self, x):
            b, t = x.shape[:2]
            return x.reshape(b, t, 3, 16, -1).mean(dim=(2, 4)).unsqueeze(-1).expand(b, t, 16, 8)

    enc = TDMPC2Encoder(latent_dim=LATENT, trunk=StubTrunk(), enc_dim=24)
    assert enc.project[0].in_features == 16 * 8
    obs = make_obs(b=5, t=2)
    z = enc(obs)  # proprio in the obs dict is ignored: pixels only
    assert z.shape == (5, 2, 1, LATENT)
    groups = z.view(5, 2, LATENT // 8, 8)
    assert torch.allclose(groups.sum(-1), torch.ones(5, 2, LATENT // 8), atol=1e-5)


def test_original_init_zeroes_reward_and_q_outputs():
    """The original zero-initializes the reward/Q output weights so initial
    predictions are uniform over bins; the target ensemble copies that."""
    model = make_model()
    assert torch.all(model.reward_head[-1].weight == 0)
    for q, tq in zip(model.qs, model.target_qs, strict=True):
        assert torch.all(q[-1].weight == 0)
        assert torch.all(tq[-1].weight == 0)


def test_simnorm_heads_end_in_layernorm():
    """mlp(out_act=...) terminates in a NormedLinear: the activation sees
    LayerNormed features (the original design)."""
    from jepa_agent.models.layers import NormedLinear

    dyn = MLPPredictor(num_tokens=1, dim=LATENT, action_emb_dim=ACT, mlp_dim=24, out_act=SimNorm(8))
    assert isinstance(dyn.net[-1], NormedLinear)
    assert isinstance(dyn.net[-1].act, SimNorm)


def test_target_qs_stay_in_eval_mode_under_train():
    """The original keeps the target Q ensemble in eval mode (its ``WorldModel.train``
    override), so TD targets never see Q dropout. Output layers are randomized here
    because the zero init makes every logit zero regardless of dropout."""
    torch.manual_seed(0)
    model = make_model(q_dropout=0.5)
    # from construction, not only after the first train()/eval() call
    assert not model.target_qs.training
    assert model.qs.training
    for q in model.target_qs:
        torch.nn.init.normal_(q[-1].weight, 0, 0.1)
    model.eval().train()
    assert model.qs.training and not model.target_qs.training
    z = model.encode(make_obs(b=4, t=1)).flatten(2)[:, 0]
    a = torch.randn(4, ACT)
    first = model.q_logits(z, a, z, target=True)
    second = model.q_logits(z, a, z, target=True)
    assert torch.equal(first, second)


def test_pi_log_prob_is_the_density_of_the_bounded_action():
    """``log_prob`` is the density of the bounded action: the tanh correction must
    include the ``action_bound`` scale. Checked against torch.distributions."""
    from torch.distributions import (
        AffineTransform,
        Independent,
        Normal,
        TanhTransform,
        TransformedDistribution,
    )

    torch.manual_seed(0)
    model = make_model(action_bound=3.0).eval()
    z = model.encode(make_obs(b=4, t=1)).flatten(2)[:, 0]
    mu, log_std_raw = model.policy(torch.cat([z, z], dim=-1)).chunk(2, dim=-1)
    log_std = model.log_std_min + 0.5 * (model.log_std_max - model.log_std_min) * (
        torch.tanh(log_std_raw) + 1
    )
    action, info = model.pi(z, z)
    dist = TransformedDistribution(
        Independent(Normal(mu, log_std.exp()), 1),
        [TanhTransform(), AffineTransform(0.0, model.action_bound)],
    )
    assert torch.allclose(info["log_prob"], dist.log_prob(action), rtol=1e-3, atol=1e-3)


def test_action_scale_maps_raw_actions_into_model_units():
    """``predict``/``rollout`` take raw fs actions and divide by ``action_scale``;
    ``next`` takes model units, so ``next(z, a / scale)`` equals ``predict`` on ``a``."""
    torch.manual_seed(0)
    model = make_model(action_bound=1.0, action_scale=3.0).eval()
    z = model.encode(make_obs(b=2, t=1)).flatten(2)[:, 0]
    a = torch.randn(2, ACT) * 3
    via_predict = model.predict(z[:, None, None], a[:, None])[:, 0, 0]
    assert torch.allclose(model.next(z, a / 3.0), via_predict, atol=1e-6)
    assert not torch.allclose(model.next(z, a), via_predict, atol=1e-3)
    assert model.action_encoder.scale == 3.0


def test_conv512_trunk_flattens_224px_to_512_features():
    from jepa_agent.models.tdmpc2 import Conv512Trunk

    trunk = Conv512Trunk(image_size=224)
    assert trunk.emb_dim == 512
    out = trunk(torch.rand(2, 3, 3, 224, 224) * 2 - 1)
    assert out.shape == (2, 3, 1, 512)


def test_direct_encoder_applies_simnorm_without_projection():
    from jepa_agent.models.tdmpc2 import Conv512Trunk, ConvTrunk, TDMPC2Encoder

    enc = TDMPC2Encoder(512, Conv512Trunk(image_size=224), direct=True)
    normalized = (torch.nn.Linear, torch.nn.LayerNorm)
    assert not any(isinstance(m, normalized) for m in enc.project.modules())
    z = enc({"visual": torch.rand(2, 2, 3, 224, 224) * 2 - 1})
    assert z.shape == (2, 2, 1, 512)
    groups = z.reshape(2, 2, 1, -1, 8)
    assert torch.allclose(groups.sum(-1), torch.ones_like(groups.sum(-1)), atol=1e-5)
    with pytest.raises(ValueError, match="direct=True needs a trunk with 512 features"):
        TDMPC2Encoder(512, ConvTrunk(image_size=224), direct=True)

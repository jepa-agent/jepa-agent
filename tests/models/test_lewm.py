"""LeWM components and composition (Maes et al., arXiv:2603.19312).

Parameter counts pin each module to LeWM's released PushT model (action dim 2
x frameskip 5 = 10); the rest is shapes, input mapping, causality, the
AdaLN-zero identity at init, and the ``per_frame`` SIGReg option.
"""

import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_module  # noqa: E402

from jepa_agent.models.build import build_jepa_wm  # noqa: E402
from jepa_agent.models.encoders import ActionEmbedder, ViTEncoder  # noqa: E402
from jepa_agent.models.objectives import (  # noqa: E402
    LossContext,
    SigReg,
    SigRegConfig,
    sigreg_epps_pulley,
)
from jepa_agent.models.predictors.adaln import AdaLNPredictor  # noqa: E402

# LeWM's released PushT model, per module (BatchNorm buffers hold no parameters).
VIT_BACKBONE = 5_501_376
VIT_PROJECTOR = 792_768
ADALN_TRANSFORMER = 10_791_360
ADALN_PRED_PROJ = 792_768
ACTION_EMBEDDER = 156_206

IMG, WIDTH, DIM = 56, 64, 16  # a small geometry for forward tests


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_encoder(**overrides):
    kwargs = dict(image_size=IMG, width=WIDTH, depth=2, heads=4, proj_hidden_dim=32, emb_dim=DIM)
    kwargs.update(overrides)
    return ViTEncoder(**kwargs)


def make_predictor(**overrides):
    kwargs = dict(
        num_tokens=1,
        dim=32,
        action_emb_dim=32,
        depth=2,
        heads=4,
        dim_head=8,
        mlp_dim=16,
        proj_hidden_dim=8,
    )
    kwargs.update(overrides)
    return AdaLNPredictor(**kwargs)


# --- parameter counts -----------------------------------------------------------


def test_vit_encoder_counts_match_the_released_model():
    encoder = ViTEncoder()
    assert count(encoder.backbone) == VIT_BACKBONE
    assert count(encoder.projector) == VIT_PROJECTOR


def test_adaln_predictor_counts_match_the_released_model():
    predictor = AdaLNPredictor(num_tokens=1, dim=192, action_emb_dim=192)
    assert count(predictor.transformer) == ADALN_TRANSFORMER
    assert count(predictor.pred_proj) == ADALN_PRED_PROJ


def test_action_embedder_count_matches_the_released_model():
    assert count(ActionEmbedder(in_chans=10)) == ACTION_EMBEDDER


# --- ViTEncoder ------------------------------------------------------------------


def test_vit_encoder_shapes():
    encoder = make_encoder().eval()
    z = encoder(torch.rand(2, 3, 3, IMG, IMG) * 2 - 1)
    assert z.shape == (2, 3, 1, DIM)
    assert encoder.emb_dim == DIM and encoder.num_tokens == 1


def test_vit_encoder_input_map():
    """[-1, 1] frames are mapped to LeWM's ImageNet-normalized float32 input."""
    encoder = make_encoder().eval()
    x = torch.rand(1, 2, 3, IMG, IMG) * 2 - 1
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    manual = (x.flatten(0, 1).float() * 0.5 + 0.5 - mean) / std
    expected = encoder.projector(encoder.backbone(manual))
    assert torch.allclose(encoder(x).squeeze(2), expected.unflatten(0, (1, 2)), atol=1e-6)


def test_vit_encoder_rejects_other_frame_sizes():
    encoder = make_encoder().eval()
    with pytest.raises(ValueError, match="positional embeddings"):
        encoder(torch.rand(1, 1, 3, 28, 28))


# --- ActionEmbedder ---------------------------------------------------------------


def test_action_embedder_shapes_and_float_cast():
    embedder = ActionEmbedder(in_chans=10, emb_dim=32)
    z = embedder(torch.randint(-3, 3, (2, 4, 10)))  # integer actions are cast
    assert z.shape == (2, 4, 1, 32)


# --- AdaLNPredictor ----------------------------------------------------------------


def test_adaln_predictor_shapes():
    predictor = make_predictor().eval()
    z, a = torch.randn(2, 3, 1, 32), torch.randn(2, 3, 1, 32)
    assert predictor(z, a).shape == z.shape


def test_adaln_predictor_rejects_unsupported_layouts():
    with pytest.raises(ValueError, match="one token per frame"):
        make_predictor(num_tokens=4)
    with pytest.raises(ValueError, match="latent width"):
        make_predictor(action_emb_dim=8)
    predictor = make_predictor().eval()
    with pytest.raises(ValueError, match="num_hist"):
        predictor(torch.randn(2, 4, 1, 32), torch.randn(2, 4, 1, 32))
    with pytest.raises(ValueError, match="action embeddings"):
        predictor(torch.randn(2, 3, 1, 32), torch.randn(2, 2, 1, 32))


def _trained_predictor():
    """A predictor whose AdaLN gates are open, so attention and actions matter."""
    torch.manual_seed(0)
    predictor = make_predictor().eval()
    for block in predictor.transformer.layers:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.5)
        torch.nn.init.normal_(block.adaLN_modulation[-1].bias, std=0.5)
    return predictor


@pytest.mark.parametrize("which", ["latent", "action"])
def test_adaln_predictor_is_causal(which):
    """Perturbing the last frame's latent or action changes only the last output."""
    predictor = _trained_predictor()
    z, a = torch.randn(1, 3, 1, 32), torch.randn(1, 3, 1, 32)
    y1 = predictor(z, a)
    z2, a2 = z.clone(), a.clone()
    # a random, not uniform, perturbation: LayerNorm removes a uniform shift
    (z2 if which == "latent" else a2)[:, -1] += torch.randn(1, 1, 32)
    y2 = predictor(z2, a2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
    assert not torch.allclose(y1[:, -1], y2[:, -1], atol=1e-4)


def test_adaln_predictor_attends_to_earlier_frames():
    """Perturbing the first frame's latent or action changes the later outputs."""
    predictor = _trained_predictor()
    z, a = torch.randn(1, 3, 1, 32), torch.randn(1, 3, 1, 32)
    y = predictor(z, a)
    z2, a2 = z.clone(), a.clone()
    z2[:, 0] += torch.randn(1, 1, 32)
    a2[:, 0] += torch.randn(1, 1, 32)
    assert not torch.allclose(y[:, -1], predictor(z2, a)[:, -1], atol=1e-4)
    assert not torch.allclose(y[:, -1], predictor(z, a2)[:, -1], atol=1e-4)


def test_adaln_blocks_start_as_the_identity():
    """AdaLN-zero: at init every block is the identity, whatever the conditioning."""
    torch.manual_seed(0)
    predictor = make_predictor().eval()
    z = torch.randn(2, 3, 1, 32)
    a = torch.randn(2, 3, 1, 32) * 5.0
    out = predictor.transformer(z.squeeze(2), a.squeeze(2))
    expected = predictor.transformer.norm(z.squeeze(2) + predictor.transformer.pos_embedding[:, :3])
    assert torch.allclose(out, expected, atol=1e-6)


# --- per_frame SIGReg ---------------------------------------------------------------


def _ctx(z):
    return LossContext(
        obs={},
        act=torch.zeros(1, 1),
        z=z,
        z_pred=z[:0],
        z_tgt=z[:0],
        heads={},
        split=lambda t: {},
    )


def test_sigreg_per_frame_is_the_mean_of_the_per_frame_statistics():
    """Each time step is its own population, scored with the same slices."""
    torch.manual_seed(0)
    z = torch.randn(4, 5, 1, 8)
    term = SigReg(num_slices=64, per_frame=True).eval()
    value = term(_ctx(z))
    config = SigRegConfig(num_slices=64)
    expected = torch.stack(
        [sigreg_epps_pulley(z[:, t], config, step=0) for t in range(z.shape[1])]
    ).mean()
    assert value.item() == pytest.approx(expected.item(), rel=1e-6)


def test_sigreg_per_frame_default_is_off():
    assert SigReg().config.per_frame is False
    assert SigReg(per_frame=True).config.per_frame is True


# --- the model config --------------------------------------------------------------


def compose_model(overrides):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name="config", overrides=["+model=lewm", *overrides])


def test_lewm_model_group_composes():
    cfg = compose_model([])
    model = cfg.model
    assert model.encoder._target_.endswith("ViTEncoder")
    assert model.predictor._target_.endswith("AdaLNPredictor")
    assert model.predictor.num_hist == 3 and model.predictor.num_pred == 1
    assert model.action_encoder._target_.endswith("ActionEmbedder")
    assert model.proprio_encoder is None
    assert not model.get("heads")
    assert model.action_emb_dim == 192 and model.image_size == 224
    assert model.train_encoder and model.train_action_encoder and model.train_predictor
    losses = model.objective.losses
    assert list(losses) == ["pred_mse", "sigreg"]
    assert losses.pred_mse.target == "online" and losses.pred_mse.weight == 1.0
    assert losses.sigreg.per_frame is True and losses.sigreg.weight == 0.09
    assert losses.sigreg.num_slices == 1024 and losses.sigreg.t_max == 3.0


TINY = [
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


def test_lewm_model_builds_and_trains_a_step():
    """model=lewm composes with base/train and build_jepa_wm builds it."""
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=["model=lewm", *TINY])
    wm = build_jepa_wm(cfg.model, action_dim=10, proprio_dim=0)
    assert wm.num_hist == 3 and wm.num_pred == 1
    torch.manual_seed(0)
    obs = {"visual": torch.rand(2, 4, 3, IMG, IMG) * 2 - 1}
    act = torch.randn(2, 4, 10)
    out = wm(obs, act)
    assert out.z.shape == (2, 4, 1, DIM)
    assert out.z_pred.shape == (2, 3, 1, DIM)
    assert set(out.logs) == {"pred_mse", "sigreg", "loss"}
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert [n for n, p in wm.named_parameters() if p.requires_grad and p.grad is None] == []

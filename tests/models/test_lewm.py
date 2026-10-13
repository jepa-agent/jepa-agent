"""LeWM components and composition (Maes et al., arXiv:2603.19312).

Parameter counts pin each module to LeWM's released PushT model (action dim 2
x frameskip 5 = 10); the rest is the input mapping, causality and AdaLN-zero
identity at init (configs: tests/projects/lewm). ``per_frame`` SIGReg is pinned to
LeWM's own values in test_sigreg.py.
"""

import pytest

torch = pytest.importorskip("torch")


from jepa_agent.models.encoders import ActionEmbedder, ViTEncoder  # noqa: E402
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


def test_parameter_counts_match_the_released_model():
    encoder = ViTEncoder()
    predictor = AdaLNPredictor(num_tokens=1, dim=192, action_emb_dim=192)
    counts = {
        "vit_backbone": count(encoder.backbone),
        "vit_projector": count(encoder.projector),
        "adaln_transformer": count(predictor.transformer),
        "adaln_pred_proj": count(predictor.pred_proj),
        "action_embedder": count(ActionEmbedder(in_chans=10)),
    }
    assert counts == {
        "vit_backbone": VIT_BACKBONE,
        "vit_projector": VIT_PROJECTOR,
        "adaln_transformer": ADALN_TRANSFORMER,
        "adaln_pred_proj": ADALN_PRED_PROJ,
        "action_embedder": ACTION_EMBEDDER,
    }


def test_vit_encoder_input_map():
    """[-1, 1] frames are mapped to LeWM's ImageNet-normalized float32 input."""
    encoder = make_encoder().eval()
    x = torch.rand(1, 2, 3, IMG, IMG) * 2 - 1
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    manual = (x.flatten(0, 1).float() * 0.5 + 0.5 - mean) / std
    expected = encoder.projector(encoder.backbone(manual))
    assert torch.allclose(encoder(x).squeeze(2), expected.unflatten(0, (1, 2)), atol=1e-6)


# --- AdaLNPredictor ----------------------------------------------------------------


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

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from jepa_agent.models import FeatureConcat, JEPAWorldModel  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402
from jepa_agent.training.losses import OnlineTarget, StopGradTarget, VICReg  # noqa: E402

B, T_HIST, T_PRED = 2, 3, 1
T = T_HIST + T_PRED
IMG, EMB, D_PROPRIO, D_ACTION = 32, 8, 3, 2
PATCHES = 4


class TinyEncoder(nn.Module):
    """Conv encoder producing a 2x2 patch grid."""

    def __init__(self):
        super().__init__()
        self.emb_dim = EMB
        self.latent_ndim = 2
        self.patch_size: int | None = None
        self.conv = nn.Conv2d(3, EMB, kernel_size=IMG // 2, stride=IMG // 2)

    def forward(self, x):
        out = self.conv(x)  # (b, EMB, 2, 2)
        return out.flatten(2).transpose(1, 2)  # (b, 4, EMB)


class TinyTokenizer(nn.Module):
    def __init__(self, in_chans, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim
        self.linear = nn.Linear(in_chans, emb_dim)

    def forward(self, x):
        return self.linear(x)


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(EMB, 3 * IMG * IMG // PATCHES)

    def forward(self, z_visual):
        b, t = z_visual.shape[:2]
        out = self.linear(z_visual)  # (b, t, p, 3*h*w/p)
        recon = out.reshape(b * t, 3, IMG, IMG)
        return recon, torch.zeros(1, device=z_visual.device)


def make_world_model(target=None, regularizers=None, decoder="yes", train_decoder=True):
    conditioner = FeatureConcat(proprio_emb_dim=D_PROPRIO, action_emb_dim=D_ACTION)
    predictor = ViTPredictor(
        num_patches=conditioner.num_tokens(PATCHES),
        num_frames=T_HIST,
        dim=conditioner.predictor_dim(EMB),
        depth=1,
        heads=2,
        mlp_dim=16,
        dim_head=4,
    )
    return JEPAWorldModel(
        image_size=IMG,
        num_hist=T_HIST,
        num_pred=T_PRED,
        encoder=TinyEncoder(),
        proprio_encoder=TinyTokenizer(2, D_PROPRIO),
        action_encoder=TinyTokenizer(2, D_ACTION),
        predictor=predictor,
        decoder=TinyDecoder() if decoder == "yes" else None,
        conditioner=conditioner,
        target=target or StopGradTarget(),
        regularizers=regularizers,
        train_encoder=True,
        train_predictor=True,
        train_decoder=train_decoder,
    )


def make_batch():
    torch.manual_seed(0)
    obs = {"visual": torch.rand(B, T, 3, IMG, IMG), "proprio": torch.randn(B, T, 2)}
    act = torch.randn(B, T, 2)
    return obs, act


def test_forward_shapes_and_keys():
    wm = make_world_model(regularizers={"vicreg": VICReg(std_coeff=1.0, cov_coeff=1.0)})
    obs, act = make_batch()
    out = wm(obs, act)
    width = EMB + D_PROPRIO + D_ACTION
    assert out.z_pred.shape == (B, T_HIST, PATCHES, width)
    assert out.visual_pred.shape == (B, T_HIST, 3, IMG, IMG)
    assert out.visual_recon.shape == (B, T, 3, IMG, IMG)
    for key in [
        "z_loss",
        "z_visual_loss",
        "z_proprio_loss",
        "vicreg_std",
        "vicreg_cov",
        "vicreg_loss_scaled",
        "decoder_recon_loss_pred",
        "decoder_loss_pred",
        "decoder_loss_reconstructed",
        "loss",
    ]:
        assert key in out.loss_components, key


def test_total_loss_composition_excludes_decoder_pred():
    """decoder_loss_pred is logged but must NOT enter the total loss."""
    wm = make_world_model(regularizers={"vicreg": VICReg(std_coeff=1.0, cov_coeff=1.0)})
    obs, act = make_batch()
    out = wm(obs, act)
    c = out.loss_components
    expected = c["z_loss"] + c["vicreg_loss_scaled"] + c["decoder_loss_reconstructed"]
    assert torch.allclose(out.loss, expected, atol=1e-6)


def test_stop_grad_blocks_target_gradients():
    wm = make_world_model(target=StopGradTarget())
    obs, act = make_batch()
    out = wm(obs, act)
    out.loss_components["z_loss"].backward()
    # With stop-grad, encoder gradients flow only through the prediction branch;
    # the online-target variant must produce different encoder gradients.
    grad_stop = wm.encoder.conv.weight.grad.clone()

    wm_online = make_world_model(target=OnlineTarget())
    wm_online.load_state_dict(wm.state_dict())
    out2 = wm_online(obs, act)
    out2.loss_components["z_loss"].backward()
    grad_online = wm_online.encoder.conv.weight.grad
    assert not torch.allclose(grad_stop, grad_online, atol=1e-8)


def test_decoder_gradient_isolation():
    """Reconstruction loss must not backprop into the encoder (detached z)."""
    wm = make_world_model()
    obs, act = make_batch()
    out = wm(obs, act)
    out.loss_components["decoder_loss_reconstructed"].backward(retain_graph=True)
    assert wm.encoder.conv.weight.grad is None
    assert wm.decoder.linear.weight.grad is not None


def test_regularizers_inactive_without_predictor():
    wm = make_world_model(regularizers={"vicreg": VICReg(std_coeff=1.0, cov_coeff=1.0)})
    wm.predictor = None
    obs, act = make_batch()
    out = wm(obs, act)
    assert "vicreg_loss_scaled" not in out.loss_components
    assert torch.allclose(out.loss, out.loss_components["decoder_loss_reconstructed"])


def test_rollout_shapes():
    wm = make_world_model().eval()
    n_init, extra = 2, 3
    obs_0 = {"visual": torch.rand(B, n_init, 3, IMG, IMG), "proprio": torch.randn(B, n_init, 2)}
    act = torch.randn(B, n_init + extra, 2)
    with torch.no_grad():
        z_obses, z = wm.rollout(obs_0, act)
    assert z.shape[1] == n_init + extra + 1
    assert z_obses["visual"].shape[:2] == (B, n_init + extra + 1)


def test_predict_rejects_token_count_mismatch():
    # The predictor's causal mask and positional embeddings are sized from
    # encoder.latent_ndim at build time; if the encoder emits a different
    # tokens-per-frame at runtime (e.g. a pooling projector whose __init__
    # reported a full patch grid), masking degenerates silently — predict
    # must fail loud instead.
    wm = make_world_model()
    width = EMB + D_PROPRIO + D_ACTION
    z_wrong = torch.randn(B, T_HIST, PATCHES + 1, width)
    with pytest.raises(ValueError, match="tokens/frame"):
        wm.predict(z_wrong)

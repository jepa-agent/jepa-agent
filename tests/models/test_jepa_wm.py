import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from jepa_agent.models import (  # noqa: E402
    ConcatEncoder,
    Decoder,
    Encoder,
    Fusion,
    JEPAWorldModel,
    MLPPoolHead,
    Modality,
    ProprioceptiveEmbedding,
)
from jepa_agent.models.objectives import (  # noqa: E402
    Covar,
    Curv,
    LatentSource,
    Objective,
    PredMSE,
    ReconMSE,
    TargetMode,
    Var,
)
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402

B, T_HIST, T_PRED = 2, 3, 1
T = T_HIST + T_PRED
IMG, EMB, D_PROPRIO, D_ACTION = 32, 8, 3, 2
PATCHES = 4


class TinyEncoder(Encoder):
    """Conv encoder producing a 2x2 patch grid."""

    def __init__(self):
        super().__init__()
        self.emb_dim = EMB
        self.num_tokens = PATCHES
        self.conv = nn.Conv2d(3, EMB, kernel_size=IMG // 2, stride=IMG // 2)

    def forward(self, x):
        b, t = x.shape[:2]
        out = self.conv(x.flatten(0, 1))  # (b*t, EMB, 2, 2)
        return out.flatten(2).transpose(1, 2).unflatten(0, (b, t))  # (b, t, 4, EMB)


class TinyDecoder(Decoder):
    def __init__(self, emb_dim=EMB, trainable=True):
        super().__init__(trainable=trainable)
        self.linear = nn.Linear(emb_dim, 3 * IMG * IMG // PATCHES)

    def check_tokens(self, num_tokens):
        if num_tokens != PATCHES:
            raise ValueError(f"TinyDecoder reads {PATCHES} tokens, got {num_tokens}")

    def forward(self, z):
        v = z[Modality.VISUAL]
        b, t = v.shape[:2]
        return self.linear(v).reshape(b, t, 3, IMG, IMG)


def make_world_model(
    fusion=Fusion.BROADCAST,
    target=TargetMode.SG,
    decoder=True,
    heads=None,
    losses=None,
    num_pred=T_PRED,
):
    d_proprio = D_PROPRIO if fusion is Fusion.BROADCAST else EMB
    d_action = D_ACTION if fusion is Fusion.BROADCAST else EMB
    encoder = ConcatEncoder(
        {
            "visual": TinyEncoder(),
            "proprio": ProprioceptiveEmbedding(
                in_chans=2, emb_dim=d_proprio, modality=Modality.PROPRIO
            ),
        },
        fusion=fusion,
    )
    action_encoder = ProprioceptiveEmbedding(in_chans=2, emb_dim=d_action, modality=Modality.ACTION)
    predictor = ViTPredictor(
        num_hist=T_HIST,
        num_pred=num_pred,
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=action_encoder.emb_dim,
        fusion=fusion,
        depth=1,
        heads=2,
        mlp_dim=16,
        dim_head=4,
    )
    all_heads = dict(heads or {})
    all_losses = {
        "pred_mse": PredMSE(target=target),
        "var": Var(weight=1.0),
        "covar": Covar(weight=1.0),
    }
    if decoder:
        all_heads["decoder"] = TinyDecoder()
        all_losses["recon_mse"] = ReconMSE()
        all_losses["pred_recon_mse"] = ReconMSE(source=LatentSource.Z_PRED, weight=0.0)
    all_losses.update(losses or {})
    return JEPAWorldModel(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        heads=all_heads,
        objective=Objective(losses=all_losses),
    )


def make_batch():
    torch.manual_seed(0)
    obs = {"visual": torch.rand(B, T, 3, IMG, IMG), "proprio": torch.randn(B, T, 2)}
    act = torch.randn(B, T, 2)
    return obs, act


@pytest.mark.parametrize("fusion", [Fusion.BROADCAST, Fusion.TOKEN])
def test_forward_shapes_and_keys(fusion):
    wm = make_world_model(fusion=fusion)
    obs, act = make_batch()
    out = wm(obs, act)
    tokens = PATCHES if fusion is Fusion.BROADCAST else PATCHES + 1
    width = EMB + D_PROPRIO if fusion is Fusion.BROADCAST else EMB
    assert out.z.shape == (B, T, tokens, width)
    assert out.z_pred.shape == (B, T_HIST, tokens, width)
    assert set(out.logs) == {"pred_mse", "var", "covar", "recon_mse", "pred_recon_mse", "loss"}
    assert wm.num_hist == T_HIST and wm.num_pred == T_PRED


def test_total_loss_is_the_weighted_sum():
    """Weight-0 terms are logged but never enter the total."""
    wm = make_world_model(losses={"var": Var(weight=2.5)})
    obs, act = make_batch()
    out = wm(obs, act)
    c = out.logs
    expected = c["pred_mse"] + 2.5 * c["var"] + c["covar"] + c["recon_mse"]
    assert torch.allclose(out.loss, expected, atol=1e-6)
    assert c["pred_recon_mse"] > 0


def test_stop_grad_blocks_target_gradients():
    wm = make_world_model(target=TargetMode.SG)
    obs, act = make_batch()
    wm(obs, act).logs["pred_mse"].backward()
    grad_stop = wm.encoder.visual.conv.weight.grad.clone()

    wm_online = make_world_model(target=TargetMode.ONLINE)
    wm_online.load_state_dict(wm.state_dict())
    wm_online(obs, act).logs["pred_mse"].backward()
    grad_online = wm_online.encoder.visual.conv.weight.grad
    assert not torch.allclose(grad_stop, grad_online, atol=1e-8)


def test_decoder_gradient_isolation():
    """Reconstruction on detached latents trains the decoder only."""
    wm = make_world_model()
    obs, act = make_batch()
    out = wm(obs, act)
    out.logs["recon_mse"].backward(retain_graph=True)
    assert wm.encoder.visual.conv.weight.grad is None
    assert wm.heads["decoder"].linear.weight.grad is not None

    wm = make_world_model(losses={"recon_mse": ReconMSE(detach=False)})
    wm(obs, act).logs["recon_mse"].backward()
    assert wm.encoder.visual.conv.weight.grad is not None


def test_pred_recon_scores_the_predicted_frames():
    wm = make_world_model()
    obs, act = make_batch()
    out = wm(obs, act)
    recon_pred = wm.decode(out.z_pred)
    expected = torch.nn.functional.mse_loss(recon_pred, obs["visual"][:, T_PRED:])
    assert torch.allclose(out.logs["pred_recon_mse"], expected, atol=1e-6)


def test_rollout_shapes_and_split():
    wm = make_world_model().eval()
    n_init, extra = 2, 3
    obs_0 = {"visual": torch.rand(B, n_init, 3, IMG, IMG), "proprio": torch.randn(B, n_init, 2)}
    act = torch.randn(B, n_init + extra, 2)
    with torch.no_grad():
        z = wm.rollout(obs_0, act)
    assert z.shape[1] == n_init + extra + 1
    z_obses = wm.encoder.split(z)
    assert z_obses[Modality.VISUAL].shape == (B, n_init + extra + 1, PATCHES, EMB)
    assert z_obses[Modality.PROPRIO].shape == (B, n_init + extra + 1, 1, D_PROPRIO)
    assert z_obses["visual"] is z_obses[Modality.VISUAL]  # plain-string keys keep working
    assert wm.decode(z).shape == (B, n_init + extra + 1, 3, IMG, IMG)


def test_rollout_with_fewer_seed_frames_than_history():
    wm = make_world_model().eval()
    obs_0 = {"visual": torch.rand(B, 1, 3, IMG, IMG), "proprio": torch.randn(B, 1, 2)}
    with torch.no_grad():
        z = wm.rollout(obs_0, torch.randn(B, 1 + 4, 2))
    assert z.shape[1] == 6


def test_predict_rejects_token_count_mismatch():
    wm = make_world_model()
    z_wrong = torch.randn(B, T_HIST, PATCHES + 1, EMB + D_PROPRIO)
    with pytest.raises(ValueError, match="tokens/frame"):
        wm.predict(z_wrong, torch.randn(B, T_HIST, 2))


def test_predict_takes_a_compiled_predictor():
    """A compiled predictor can be passed to ``predict``."""
    wm = make_world_model().eval()
    z = torch.randn(B, T_HIST, PATCHES, EMB + D_PROPRIO)
    act = torch.randn(B, T_HIST, 2)
    compiled = torch.compile(wm.predictor, backend="eager")
    with torch.no_grad():
        assert torch.allclose(wm.predict(z, act, predictor=compiled), wm.predict(z, act))


def test_missing_head_fails_at_construction():
    with pytest.raises(ValueError, match="agg"):
        make_world_model(losses={"curv": Curv(head="agg")})


def test_unknown_modality_fails_at_construction():
    """A term that names a stream the encoder does not produce fails at build,
    not with a KeyError inside the first forward."""
    with pytest.raises(ValueError, match="does not produce"):
        make_world_model(losses={"pred_mse_action": PredMSE(modality=Modality.ACTION)})
    wm = make_world_model(losses={"pred_mse_proprio": PredMSE(modality=Modality.PROPRIO)})
    assert wm.encoder.modalities == (Modality.VISUAL, Modality.PROPRIO)


def test_head_name_clash_rejected():
    with pytest.raises(ValueError, match="clash"):
        make_world_model(heads={"encoder": TinyDecoder()})


def test_unused_trainable_head_fails_at_construction():
    """Unscored trainable parameters would never get a gradient and break DDP;
    an inference-only head must say trainable=False."""
    agg = MLPPoolHead(num_tokens=PATCHES, in_dim=EMB, out_dim=6, hidden_dim=12)
    with pytest.raises(ValueError, match="read by no loss term"):
        make_world_model(heads={"agg": agg})
    frozen = MLPPoolHead(num_tokens=PATCHES, in_dim=EMB, out_dim=6, hidden_dim=12, trainable=False)
    wm = make_world_model(heads={"agg": frozen})
    assert "agg" in wm.heads


def test_pooled_curvature_through_a_head():
    agg = MLPPoolHead(num_tokens=PATCHES, in_dim=EMB, out_dim=6, hidden_dim=12)
    wm = make_world_model(heads={"agg": agg}, losses={"curv": Curv(head="agg", weight=1.0)})
    obs, act = make_batch()
    out = wm(obs, act)
    assert wm.head("agg", out.z).shape == (B, T, 6)
    out.logs["curv"].backward()
    assert wm.encoder.visual.conv.weight.grad is not None  # straightening reaches the encoder
    assert agg.mlp[0].weight.grad is not None
    with pytest.raises(KeyError, match="no head"):
        wm.head("idm", out.z)


def test_disabled_terms_are_skipped():
    wm = make_world_model()
    wm.objective.term("recon_mse").enabled = False
    obs, act = make_batch()
    out = wm(obs, act)
    assert "recon_mse" not in out.logs
    assert torch.allclose(out.loss, out.logs["pred_mse"] + out.logs["var"] + out.logs["covar"])


def test_frozen_heads_have_no_trainable_parameters():
    wm = make_world_model(
        heads={"agg": MLPPoolHead(num_tokens=PATCHES, in_dim=EMB, out_dim=6, trainable=False)},
        losses={"curv": Curv(head="agg")},
    )
    assert not any(p.requires_grad for p in wm.heads["agg"].parameters())
    assert all(p.requires_grad for p in wm.heads["decoder"].parameters())
    assert all(p.requires_grad for p in wm.encoder.parameters())


def test_num_pred_is_the_prediction_horizon():
    """DINO-WM semantics: the prediction for history frame t is scored against
    frame t + num_pred; rollout appends predictions as next frames, so it needs 1."""
    wm = make_world_model(num_pred=2, decoder=False, losses={"pred_mse": PredMSE()})
    frames = T_HIST + 2
    obs = {"visual": torch.rand(B, frames, 3, IMG, IMG), "proprio": torch.randn(B, frames, 2)}
    act = torch.randn(B, frames, 2)
    out = wm(obs, act)
    assert out.z.shape[1] == frames and out.z_pred.shape[1] == T_HIST
    expected = torch.nn.functional.mse_loss(out.z_pred, out.z[:, 2:].detach())
    assert torch.allclose(out.logs["pred_mse"], expected)
    with pytest.raises(NotImplementedError, match="num_pred=2"):
        wm.rollout({k: v[:, :1] for k, v in obs.items()}, act[:, :3])


def test_rollout_from_z_matches_an_independent_reference():
    """Compare against a rollout written out by hand, not against the wrapper.

    Comparing rollout to rollout_from_z is tautological -- rollout calls it.
    This recomputes the autoregressive loop independently, so a broken history
    window, a shifted action or a dropped seed frame fails here.
    """
    wm = make_world_model(num_pred=1)
    obs, act = make_batch()
    with torch.no_grad():
        got = wm.rollout_from_z(z=wm.encode(obs), act=act)

        z = wm.encode(obs)
        num_init = z.shape[1]
        for k in range(num_init, act.shape[1] + 1):
            z_hist = z[:, -wm.num_hist :]
            a_hist = act[:, :k][:, -z_hist.shape[1] :]
            z = torch.cat([z, wm.predict(z_hist, a_hist)[:, -1:]], dim=1)

    assert got.shape == z.shape
    assert torch.allclose(got, z, atol=1e-6)


def test_rollout_guard_fires_before_encoding(monkeypatch):
    """An unsupported horizon must fail without touching the observations."""
    wm = make_world_model(num_pred=2)
    obs, act = make_batch()
    calls = 0
    real_encode = wm.encode

    def counting_encode(o):
        nonlocal calls
        calls += 1
        return real_encode(o)

    monkeypatch.setattr(wm, "encode", counting_encode)
    with pytest.raises(NotImplementedError, match="num_pred"):
        wm.rollout(obs_0=obs, act=act)
    assert calls == 0, "rollout encoded before checking the horizon"
    with pytest.raises(NotImplementedError, match="num_pred"):
        wm.rollout_from_z(z=real_encode(obs), act=act)

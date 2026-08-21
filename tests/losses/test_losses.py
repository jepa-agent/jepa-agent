"""Loss-math parity tests.

The reference implementations below are copied verbatim from the original
codebase (VWorldModel) so any drift in the refactored versions is caught here.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from jepa_agent.training.losses import (  # noqa: E402
    Curvature,
    LossContext,
    OnlineTarget,
    StopGradTarget,
    VICReg,
    prediction_loss,
)
from jepa_agent.models.conditioning import FeatureConcat, TokenConcat  # noqa: E402

B, T, P, D = 2, 5, 4, 6


# --- reference implementations (verbatim from the original model) -------------


def ref_vcreg_std_loss(z):
    x = z.reshape(-1, z.shape[-1])
    std_x = torch.sqrt(x.var(dim=0) + 1e-4)
    return torch.mean(F.relu(1 - std_x))


def ref_vcreg_cov_loss(z):
    x = z.reshape(-1, z.shape[-1])
    _, d = x.shape
    x = x - x.mean(dim=0)
    cov_x = (x.T @ x) / (x.shape[0] - 1)
    n, _ = cov_x.shape
    off_diag = cov_x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    return off_diag.pow(2).sum() / d


def ref_cos_curvature(v1, v2, eps=1e-6, step_thresh=1e-6):
    cos = F.cosine_similarity(v1, v2, dim=-1, eps=eps)
    loss = 1.0 - cos
    if step_thresh > 0:
        mask = (v1.norm(dim=-1) > step_thresh) & (v2.norm(dim=-1) > step_thresh)
        loss = loss[mask]
    return loss.mean()


# ------------------------------------------------------------------------------


def make_ctx(z, conditioner, model=None):
    return LossContext(z=z, z_pred=None, z_tgt=None, conditioner=conditioner, model=model)


def test_vicreg_matches_reference():
    torch.manual_seed(0)
    cond = FeatureConcat(proprio_emb_dim=2, action_emb_dim=3)
    z = torch.randn(B, T, P, D + cond.proprio_dim + cond.action_dim)
    reg = VICReg(std_coeff=10.0, cov_coeff=1.5)
    out = reg(make_ctx(z, cond))
    z_in = z[..., : -cond.action_dim]
    expected_std = ref_vcreg_std_loss(z_in)
    expected_cov = ref_vcreg_cov_loss(z_in)
    assert torch.allclose(out.logs["std"], expected_std)
    assert torch.allclose(out.logs["cov"], expected_cov)
    assert torch.allclose(out.loss, expected_std * 10.0 + expected_cov * 1.5)


def test_curvature_cos_matches_reference():
    torch.manual_seed(1)
    cond = TokenConcat(proprio_emb_dim=D, action_emb_dim=D)
    z = torch.randn(B, T, P + 2, D)
    reg = Curvature(mode="cos", weight=0.01)
    out = reg(make_ctx(z, cond))
    feats = z[:, :, :-2, :]
    v1 = feats[:, 1:-1] - feats[:, :-2]
    v2 = feats[:, 2:] - feats[:, 1:-1]
    expected = ref_cos_curvature(v1, v2)
    assert torch.allclose(out.logs["curv"], expected)
    assert torch.allclose(out.loss, expected * 0.01)


def test_curvature_aggcos_uses_encoder_agg():
    torch.manual_seed(2)
    cond = TokenConcat(proprio_emb_dim=D, action_emb_dim=D)
    z = torch.randn(B, T, P + 2, D)
    model = SimpleNamespace(encoder=SimpleNamespace(agg=lambda tokens: tokens.mean(dim=1)))
    reg = Curvature(mode="aggcos", weight=1.0)
    out = reg(make_ctx(z, cond, model=model))
    feats = z[:, :, :-2, :]
    pooled = feats.reshape(B * T, P, D).mean(dim=1).reshape(B, T, -1)
    v1 = pooled[:, 1:-1] - pooled[:, :-2]
    v2 = pooled[:, 2:] - pooled[:, 1:-1]
    assert torch.allclose(out.logs["curv"], ref_cos_curvature(v1, v2))


def test_curvature_aggcos_requires_agg():
    cond = TokenConcat(proprio_emb_dim=D, action_emb_dim=D)
    z = torch.randn(B, T, P + 2, D)
    model = SimpleNamespace(encoder=SimpleNamespace())
    with pytest.raises(ValueError, match="aggcos"):
        Curvature(mode="aggcos")(make_ctx(z, cond, model=model))


def test_curvature_needs_three_frames():
    cond = TokenConcat(proprio_emb_dim=D, action_emb_dim=D)
    z = torch.randn(B, 2, P + 2, D)
    with pytest.raises(ValueError, match="3 frames"):
        Curvature(mode="cos")(make_ctx(z, cond))


def test_curvature_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown curvature mode"):
        Curvature(mode="bogus")  # type: ignore[arg-type]


def test_prediction_loss_matches_legacy_slicing_feature_concat():
    torch.manual_seed(3)
    cond = FeatureConcat(proprio_emb_dim=2, action_emb_dim=3, num_proprio_repeat=2)
    width = D + cond.proprio_dim + cond.action_dim
    z_pred, z_tgt = torch.randn(B, T, P, width), torch.randn(B, T, P, width)
    losses = prediction_loss(z_pred, z_tgt, cond)
    p_dim, a_dim = cond.proprio_dim, cond.action_dim
    assert torch.allclose(
        losses.visual, F.mse_loss(z_pred[..., : -(p_dim + a_dim)], z_tgt[..., : -(p_dim + a_dim)])
    )
    assert torch.allclose(
        losses.proprio,
        F.mse_loss(z_pred[..., -(p_dim + a_dim) : -a_dim], z_tgt[..., -(p_dim + a_dim) : -a_dim]),
    )
    assert torch.allclose(losses.total, F.mse_loss(z_pred[..., :-a_dim], z_tgt[..., :-a_dim]))


def test_prediction_loss_matches_legacy_slicing_token_concat():
    torch.manual_seed(4)
    cond = TokenConcat(proprio_emb_dim=D, action_emb_dim=D)
    z_pred, z_tgt = torch.randn(B, T, P + 2, D), torch.randn(B, T, P + 2, D)
    losses = prediction_loss(z_pred, z_tgt, cond)
    assert torch.allclose(losses.visual, F.mse_loss(z_pred[:, :, :-2, :], z_tgt[:, :, :-2, :]))
    assert torch.allclose(losses.proprio, F.mse_loss(z_pred[:, :, -2, :], z_tgt[:, :, -2, :]))
    assert torch.allclose(losses.total, F.mse_loss(z_pred[:, :, :-1, :], z_tgt[:, :, :-1, :]))


def test_prediction_loss_without_proprio_is_zero_proprio_term():
    cond = FeatureConcat(proprio_emb_dim=0, action_emb_dim=3)
    width = D + cond.action_dim
    z_pred, z_tgt = torch.randn(B, T, P, width), torch.randn(B, T, P, width)
    losses = prediction_loss(z_pred, z_tgt, cond)
    assert losses.proprio.item() == 0.0
    assert torch.allclose(losses.total, F.mse_loss(z_pred[..., :-3], z_tgt[..., :-3]))


def test_target_strategies_detach_semantics():
    model = cast(Any, SimpleNamespace(num_pred=1))
    z = torch.randn(B, T, P, D, requires_grad=True) * 2
    stop = StopGradTarget().build_targets(model, {}, torch.zeros(1), z)
    online = OnlineTarget().build_targets(model, {}, torch.zeros(1), z)
    assert stop.shape == (B, T - 1, P, D)
    assert not stop.requires_grad
    assert online.requires_grad
    assert torch.equal(stop, z[:, 1:].detach())

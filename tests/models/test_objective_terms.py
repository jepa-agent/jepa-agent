"""Loss-math parity tests.

The reference implementations below are copied verbatim from the original
codebase (VWorldModel) so any drift in the refactored terms is caught here.
"""

import inspect
from typing import ClassVar

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.models import AvgPoolHead, Modality  # noqa: E402
from jepa_agent.models.objectives import (  # noqa: E402
    Covar,
    Curv,
    LatentSource,
    Loss,
    LossContext,
    Objective,
    PredMSE,
    ReconMSE,
    TargetMode,
    Var,
    cos_curvature,
)

B, T, P, D, D_PROPRIO = 2, 5, 4, 6, 2
WIDTH = D + D_PROPRIO  # broadcast layout: [visual | proprio]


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


def split(z):
    """The broadcast layout's views: visual features, then proprio read off token 0."""
    return {Modality.VISUAL: z[..., :D], Modality.PROPRIO: z[:, :, :1, D:]}


class CountingSplit:
    def __init__(self):
        self.calls = 0

    def __call__(self, z):
        self.calls += 1
        return split(z)


def make_ctx(z=None, z_pred=None, z_tgt=None, heads=None, obs=None, splitter=split):
    z = torch.randn(B, T, P, WIDTH) if z is None else z
    z_pred = z[:, :-1] if z_pred is None else z_pred
    z_tgt = z[:, 1:] if z_tgt is None else z_tgt
    return LossContext(
        obs=obs or {},
        act=torch.zeros(B, T, 2),
        z=z,
        z_pred=z_pred,
        z_tgt=z_tgt,
        heads=heads or {},
        split=splitter,
    )


def test_var_and_covar_match_reference():
    torch.manual_seed(0)
    ctx = make_ctx()
    assert torch.allclose(Var()(ctx), ref_vcreg_std_loss(ctx.z))
    assert torch.allclose(Covar()(ctx), ref_vcreg_cov_loss(ctx.z))


def test_curvature_per_token_matches_reference():
    torch.manual_seed(1)
    ctx = make_ctx()
    feats = ctx.z[..., :D]
    v1 = feats[:, 1:-1] - feats[:, :-2]
    v2 = feats[:, 2:] - feats[:, 1:-1]
    assert torch.allclose(Curv(weight=0.01)(ctx), ref_cos_curvature(v1, v2))


def test_curvature_through_a_pooling_head_matches_reference():
    torch.manual_seed(2)
    ctx = make_ctx(heads={"agg": AvgPoolHead()})
    pooled = ctx.z[..., :D].mean(dim=2)  # (b, T, D)
    v1 = pooled[:, 1:-1] - pooled[:, :-2]
    v2 = pooled[:, 2:] - pooled[:, 1:-1]
    curv = Curv(head="agg")
    assert curv.head == "agg"
    assert torch.allclose(curv(ctx), ref_cos_curvature(v1, v2))


def test_curvature_is_zero_not_nan_when_every_step_is_stationary():
    still = torch.ones(2, 5, 3, 6, requires_grad=True)  # no motion: every step masked out
    value = cos_curvature(still)
    assert torch.isfinite(value) and value.item() == 0.0
    value.backward()
    assert torch.all(still.grad == 0)
    # a partly stationary batch still averages over the moving steps only
    moving = torch.randn(2, 5, 3, 6)
    moving[0] = 1.0  # sample 0 stationary, sample 1 moving
    v1, v2 = moving[:, 1:-1] - moving[:, :-2], moving[:, 2:] - moving[:, 1:-1]
    assert torch.allclose(cos_curvature(moving), ref_cos_curvature(v1, v2))


def test_curvature_needs_three_frames():
    ctx = make_ctx(z=torch.randn(B, 2, P, WIDTH))
    with pytest.raises(ValueError, match="3 frames"):
        Curv()(ctx)


def test_pred_mse_is_the_fused_mse_with_target_modes():
    torch.manual_seed(3)
    z = torch.randn(B, T, P, WIDTH, requires_grad=True)
    ctx = make_ctx(z=z)
    assert torch.allclose(PredMSE()(ctx), F.mse_loss(ctx.z_pred, ctx.z_tgt))

    PredMSE(target=TargetMode.SG)(ctx).backward()
    grad_sg = z.grad.clone()
    z.grad = None
    PredMSE(target=TargetMode.ONLINE)(ctx).backward()
    assert not torch.allclose(grad_sg, z.grad)
    # stop-grad: no gradient reaches the target frames' exclusive slice
    assert torch.count_nonzero(grad_sg[:, -1]) == 0

    assert PredMSE(target="online").target is TargetMode.ONLINE
    with pytest.raises(NotImplementedError, match="EMA"):
        PredMSE(target=TargetMode.EMA)


def test_pred_mse_per_modality_view():
    torch.manual_seed(4)
    ctx = make_ctx()
    expected = F.mse_loss(ctx.z_pred[:, :, :1, D:], ctx.z_tgt[:, :, :1, D:])
    assert torch.allclose(PredMSE(modality=Modality.PROPRIO, weight=0.0)(ctx), expected)


class PixelHead(nn.Module):
    """Sums the visual tokens into a constant 'image' so gradients are traceable."""

    def forward(self, z):
        v = z[Modality.VISUAL]
        return v.sum(dim=(2, 3))[:, :, None, None, None].expand(-1, -1, 3, 4, 4)


def test_recon_mse_sources_and_detach():
    torch.manual_seed(5)
    z = torch.randn(B, T, P, WIDTH, requires_grad=True)
    obs = {"visual": torch.rand(B, T, 3, 4, 4)}
    ctx = make_ctx(z=z, heads={"decoder": PixelHead()}, obs=obs)

    recon = ReconMSE()(ctx)
    assert not recon.requires_grad  # detached by default: nothing upstream to train

    ReconMSE(detach=False)(ctx).backward()
    assert z.grad is not None

    pred_recon = ReconMSE(source=LatentSource.Z_PRED)(ctx)
    expected = F.mse_loss(PixelHead()(split(ctx.z_pred.detach())), obs["visual"][:, 1:])
    assert torch.allclose(pred_recon, expected)
    assert ReconMSE(source="z_pred").source is LatentSource.Z_PRED


def test_objective_is_the_weighted_sum_and_skips_disabled_terms():
    torch.manual_seed(6)
    ctx = make_ctx()
    objective = Objective(
        losses={"pred_mse": PredMSE(), "var": Var(weight=3.0), "covar": Covar(weight=0.0)}
    )
    logs = objective(ctx)
    assert set(logs) == {"pred_mse", "var", "covar", "loss"}
    assert torch.allclose(logs["loss"], logs["pred_mse"] + 3.0 * logs["var"])
    assert objective.required_heads == set()

    objective.term("var").enabled = False
    logs = objective(ctx)
    assert "var" not in logs and torch.allclose(logs["loss"], logs["pred_mse"])


def test_loss_context_splits_lazily_and_once():
    splitter = CountingSplit()
    ctx = make_ctx(splitter=splitter)
    assert splitter.calls == 0
    _ = ctx.z_split[Modality.VISUAL]
    _ = ctx.z_split[Modality.PROPRIO]
    assert splitter.calls == 1
    _ = ctx.z_pred_split
    assert splitter.calls == 2


def test_loss_is_abstract():
    with pytest.raises(TypeError):
        Loss()  # type: ignore[abstract]


# --- the shared field contract ------------------------------------------------

LOSS_FIELDS = {"head", "source", "modality", "target", "detach"}

# Each shipped term's own hyperparameters, reviewed by name. A declaration
# must equal its entry, so a term cannot self-authorize a renamed shared
# concept (``stop_gradient`` for ``detach``, say).
TERM_PARAMS = {
    "Covar": set(),
    "Curv": set(),
    "InverseDynamicsMSE": {"hidden_dim"},
    "PredMSE": set(),
    "ReconMSE": set(),
    "SigReg": {
        "num_slices",
        "num_points",
        "t_max",
        "slice_seed",
        "width_scaled",
        "per_frame",
    },
    "Var": set(),
    "VarianceFloor": {
        "form",
        "threshold",
        "std",
        "epsilon",
        "num_slices",
        "slice_seed",
        "slow_groups",
        "slow_blocks",
        "slow_weight",
    },
}


def all_loss_terms():
    pending, seen = [Loss], []
    while pending:
        cls = pending.pop()
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("jepa_agent.") and sub not in seen:
                seen.append(sub)
                pending.append(sub)
    return seen


def check_term_signature(cls):
    """The constructor contract for one term: ``weight``, the ``LOSS_FIELDS``,
    and the term's own ``params`` — nothing else, every declared name is a
    real named argument that shadows no shared field, and the declaration
    equals the reviewed ``TERM_PARAMS`` entry."""
    parameters = inspect.signature(cls.__init__).parameters
    catch_all = [
        name
        for name, param in parameters.items()
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
    ]
    assert not catch_all, f"{cls.__name__} takes {catch_all}: every knob must be a named parameter"
    params = set(parameters) - {"self"}
    extra = params - LOSS_FIELDS - {"weight"} - set(cls.params)
    assert not extra, (
        f"{cls.__name__} adds {sorted(extra)}: use a Loss field or declare it in params"
    )
    stale = set(cls.params) - params
    assert not stale, (
        f"{cls.__name__} declares {sorted(stale)} in params but takes no such argument"
    )
    shadowed = set(cls.params) & (LOSS_FIELDS | {"weight"})
    assert not shadowed, (
        f"{cls.__name__} declares {sorted(shadowed)} in params: a shared field name "
        "cannot name a hyperparameter"
    )
    allowed = TERM_PARAMS.get(cls.__name__)
    assert allowed is not None, (
        f"{cls.__name__} is missing from TERM_PARAMS: review its hyperparameters and add them there"
    )
    assert set(cls.params) == allowed, (
        f"{cls.__name__} declares {sorted(set(cls.params))} but TERM_PARAMS allows "
        f"{sorted(allowed)}"
    )


def test_terms_only_expose_the_declared_fields():
    """A term's constructor takes ``weight``, the shared fields, and its own ``params``."""
    for cls in all_loss_terms():
        check_term_signature(cls)


def test_a_term_with_an_undeclared_hyperparameter_fails_the_contract():
    class Undeclared(Loss):
        def __init__(self, *, temperature: float = 1.0) -> None:
            super().__init__()
            self.temperature = temperature

        def forward(self, ctx):
            return ctx.z.sum()

    with pytest.raises(AssertionError, match="temperature"):
        check_term_signature(Undeclared)


def test_a_stale_params_declaration_fails_the_contract():
    class Stale(Loss):
        params: ClassVar[tuple[str, ...]] = ("num_slices",)

        def forward(self, ctx):
            return ctx.z.sum()

    with pytest.raises(AssertionError, match="num_slices"):
        check_term_signature(Stale)


def test_a_declared_alias_of_a_shared_concept_fails_the_allowlist():
    class SigReg(Loss):  # shadows the shipped name so its TERM_PARAMS entry applies
        params: ClassVar[tuple[str, ...]] = ("stop_gradient",)

        def __init__(self, *, stop_gradient: bool = True) -> None:
            super().__init__()
            self.detach = stop_gradient

        def forward(self, ctx):
            return ctx.z.sum()

    with pytest.raises(AssertionError, match="TERM_PARAMS"):
        check_term_signature(SigReg)


def test_a_declared_name_cannot_shadow_a_shared_field():
    class Renamed(Loss):
        params: ClassVar[tuple[str, ...]] = ("head",)

        def __init__(self, *, head: str | None = None) -> None:
            super().__init__()
            self.head = head

        def forward(self, ctx):
            return ctx.z.sum()

    with pytest.raises(AssertionError, match="head"):
        check_term_signature(Renamed)


def test_a_kwargs_catch_all_fails_the_contract():
    class CatchAll(Loss):
        params: ClassVar[tuple[str, ...]] = ("options",)

        def __init__(self, **options) -> None:
            super().__init__()
            self.options = options

        def forward(self, ctx):
            return ctx.z.sum()

    with pytest.raises(AssertionError, match="named parameter"):
        check_term_signature(CatchAll)


@pytest.mark.parametrize("cls", all_loss_terms(), ids=lambda c: c.__name__)
def test_term_fields_have_the_declared_types(cls):
    """The constructed term's fields: its constructor sets and coerces them."""
    term = cls()
    assert term.head is None or isinstance(term.head, str)
    assert isinstance(term.source, LatentSource)
    assert term.modality is None or isinstance(term.modality, Modality)
    assert term.target is None or isinstance(term.target, TargetMode)
    assert isinstance(term.detach, bool)


def test_term_defaults_state_each_side():
    assert PredMSE().source is LatentSource.Z_PRED and PredMSE().detach is False
    assert PredMSE().target is TargetMode.ONLINE
    assert ReconMSE().modality is Modality.VISUAL and ReconMSE().target is None
    assert ReconMSE(modality="visual").modality is Modality.VISUAL
    assert Curv(head="agg").head == "agg" and Curv().source is LatentSource.Z

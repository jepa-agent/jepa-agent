import pytest

torch = pytest.importorskip("torch")

from typing import Any, cast  # noqa: E402

from torch import nn  # noqa: E402

from jepa_agent.models import Fusion  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor, block_causal_mask  # noqa: E402

D_ACT = 4


def make_predictor(num_tokens=4, num_hist=3, dim=16, fusion=Fusion.BROADCAST, action_emb_dim=D_ACT):
    return ViTPredictor(
        num_hist=num_hist,
        num_pred=1,
        num_tokens=num_tokens,
        dim=dim,
        action_emb_dim=action_emb_dim,
        fusion=fusion,
        depth=2,
        heads=2,
        mlp_dim=32,
        dim_head=8,
    )


def make_inputs(b=2, t=3, p=4, dim=16, d_act=D_ACT):
    return torch.randn(b, t, p, dim), torch.randn(b, t, 1, d_act)


@pytest.mark.parametrize("fusion", [Fusion.BROADCAST, Fusion.TOKEN])
def test_output_matches_observation_layout(fusion):
    # The original hardcoded the causal mask to CUDA; CPU must work now.
    d_act = D_ACT if fusion is Fusion.BROADCAST else 16
    predictor = make_predictor(fusion=fusion, action_emb_dim=d_act)
    z, a = make_inputs(d_act=d_act)
    out = predictor(z, a)
    assert out.shape == z.shape  # action tokens/dims never leak out


def test_broadcast_widens_tokens_and_token_appends_one():
    assert make_predictor(fusion=Fusion.BROADCAST).model_dim == 16 + D_ACT
    assert make_predictor(fusion=Fusion.BROADCAST).seq_tokens == 4
    token = make_predictor(fusion=Fusion.TOKEN, action_emb_dim=16)
    assert token.model_dim == 16 and token.seq_tokens == 5
    assert token.pos_embedding.shape == (1, 3 * 5, 16)


@pytest.mark.parametrize("fusion", [Fusion.BROADCAST, Fusion.TOKEN])
def test_mask_follows_the_fused_input(fusion):
    """The mask is built from the fused tensor at forward time: one block per
    frame actually given, one row per token the transformer sees (including the
    appended action token), so it cannot disagree with the input."""
    d_act = D_ACT if fusion is Fusion.BROADCAST else 16
    predictor = make_predictor(num_tokens=4, num_hist=3, fusion=fusion, action_emb_dim=d_act)
    seen: list[Any] = []
    attention = cast(nn.ModuleList, predictor.transformer.layers[0])[0]
    attention.register_forward_hook(lambda _module, args, _out: seen.append(args[1]))
    for t in (2, 3):
        z, a = make_inputs(t=t, p=4, d_act=d_act)
        predictor(z, a)
        n = t * predictor.seq_tokens
        assert seen[-1].shape == (n, n)
        assert torch.equal(seen[-1], block_causal_mask(predictor.seq_tokens, t))
    assert predictor.pos_embedding.shape[1] == 3 * predictor.seq_tokens


def test_rejects_more_frames_than_num_hist():
    predictor = make_predictor(num_hist=3)
    z, a = make_inputs(t=4)
    with pytest.raises(ValueError, match="num_hist"):
        predictor(z, a)


def test_rejects_misaligned_action_frames():
    predictor = make_predictor()
    z, _ = make_inputs(t=3)
    _, a = make_inputs(t=2)
    with pytest.raises(ValueError, match="aligned"):
        predictor(z, a)


def test_token_fusion_requires_matching_width():
    with pytest.raises(ValueError, match="TOKEN fusion"):
        make_predictor(fusion=Fusion.TOKEN, action_emb_dim=D_ACT)


def test_mask_is_block_causal():
    mask = block_causal_mask(2, 3)
    assert mask.shape == (6, 6) and mask.dtype == torch.bool
    # frame i attends to patches of frames <= i
    assert mask[:2, :2].all() and not mask[:2, 2:].any()
    assert mask[2:4, :4].all() and not mask[2:4, 4:].any()
    assert mask[4:, :].all()


@pytest.mark.parametrize("fusion", [Fusion.BROADCAST, Fusion.TOKEN])
def test_causality(fusion):
    """Perturbing a later frame (latent or action) must not change earlier outputs."""
    torch.manual_seed(0)
    d_act = D_ACT if fusion is Fusion.BROADCAST else 16
    predictor = make_predictor(fusion=fusion, action_emb_dim=d_act).eval()
    z, a = make_inputs(b=1, d_act=d_act)
    y1 = predictor(z, a)
    z2, a2 = z.clone(), a.clone()
    # Perturb one feature dim of the last frame. A uniform shift across all
    # dims would be cancelled exactly by the first LayerNorm.
    z2[:, -1, :, 0] += 10.0
    a2[:, -1, :, 0] += 10.0
    y2 = predictor(z2, a2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
    assert not torch.allclose(y1[:, -1], y2[:, -1], atol=1e-6)


def test_actions_condition_the_prediction():
    torch.manual_seed(0)
    predictor = make_predictor().eval()
    z, a = make_inputs()
    assert not torch.allclose(predictor(z, a), predictor(z, a + 1.0), atol=1e-6)


def test_shorter_history_than_num_hist_runs():
    predictor = make_predictor(num_hist=3).eval()
    z, a = make_inputs(t=2)
    assert predictor(z, a).shape == z.shape


def test_rejects_token_count_and_action_shape_mismatch():
    predictor = make_predictor()
    z, a = make_inputs(p=5)
    with pytest.raises(ValueError, match="tokens/frame"):
        predictor(z, a)
    z, a = make_inputs()
    with pytest.raises(ValueError, match="action embeddings"):
        predictor(z, torch.randn(2, 3, 1, D_ACT + 1))


def test_two_predictors_coexist():
    # The original kept mask geometry in module-level globals: a second
    # instantiation corrupted the first. Both sizes must work in one process.
    small = make_predictor(num_tokens=2, num_hist=2)
    large = make_predictor(num_tokens=6, num_hist=4)
    z, a = make_inputs(t=2, p=2)
    assert small(z, a).shape == z.shape
    z, a = make_inputs(t=4, p=6)
    assert large(z, a).shape == z.shape


def test_no_mask_state():
    """Nothing about the mask is a parameter or buffer: it is derived per forward."""
    predictor = make_predictor()
    assert not any("mask" in k for k in predictor.state_dict())
    assert not any("mask" in name for name, _ in predictor.named_buffers())


def test_select_params_last_block():
    """The predictor carries no TTA knowledge; the adaptation-side selector
    resolves 'last_block' to the last transformer block plus the final norm."""
    from jepa_agent.agents.adajepa import select_params

    predictor = make_predictor()
    selected = select_params(predictor, "last_block")
    expected = {
        id(p)
        for p in [
            *predictor.transformer.layers[-1].parameters(),
            *predictor.transformer.norm.parameters(),
        ]
    }
    assert {id(p) for p in selected} == expected
    assert len(select_params(predictor, "all")) == len(list(predictor.parameters()))


def test_fused_attention_matches_the_manual_computation():
    """The fused kernel must agree with matmul -> mask -> softmax -> matmul.

    BOTH paths run in float32: this isolates the kernel swap, not precision.
    Under bfloat16 the same comparison is about 3.4e-03, roughly 28,000 times
    larger, so this bound must not be read as covering reduced precision.

    Locks in the swap: if someone later changes the scale, the mask polarity or
    the kernel call, this fails rather than quietly shifting every plan.
    """
    import torch
    from einops import rearrange

    from jepa_agent.models.predictors.vit import Attention, block_causal_mask

    torch.manual_seed(0)
    heads, dim, dim_head = 4, 404, 64
    att = Attention(dim=dim, heads=heads, dim_head=dim_head, dropout=0.1).eval()
    mask = block_causal_mask(num_tokens=3, num_frames=3)
    x = torch.randn(2, mask.shape[-1], dim)

    fused = att(x, mask)

    normed = att.norm(x)
    qkv = att.to_qkv(normed).chunk(3, dim=-1)
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in qkv)
    dots = torch.matmul(q, k.transpose(-1, -2)) * att.scale
    dots = dots.masked_fill(~mask, float("-inf"))
    manual = att.to_out(
        rearrange(torch.matmul(torch.softmax(dots, dim=-1), v), "b h n d -> b n (h d)")
    )

    max_diff = (fused - manual).abs().max().item()
    assert max_diff < 1e-6, f"fused attention drifted from the manual path: {max_diff:.2e}"


def test_attention_mask_must_stay_boolean():
    """A float mask is added to the scores; a bool one filters them.

    Attention.forward refuses a non-bool mask rather than silently attending
    everywhere, so this asserts the refusal instead of demonstrating the
    misbehaviour.
    """
    import pytest
    import torch

    from jepa_agent.models.predictors.vit import Attention, block_causal_mask

    torch.manual_seed(0)
    att = Attention(dim=404, heads=4, dim_head=64, dropout=0.0).eval()
    mask = block_causal_mask(num_tokens=3, num_frames=3)
    x = torch.randn(2, mask.shape[-1], 404)

    assert mask.dtype == torch.bool
    att(x, mask)  # the bool mask is accepted

    with pytest.raises(TypeError, match="must be bool"):
        att(x, mask.float())


def test_training_never_uses_the_fused_kernel(monkeypatch):
    """Training must take the explicit path: the fused kernel under bf16 collapses
    stop-gradient training (#135). Eval still reaches the kernel, which shows the
    patch is on the call the module actually makes."""
    import jepa_agent.models.predictors.vit as vit

    def fused(*args, **kwargs):
        raise AssertionError("fused kernel called")

    monkeypatch.setattr(vit.F, "scaled_dot_product_attention", fused)
    att = vit.Attention(dim=404, heads=4, dim_head=64, dropout=0.1)
    mask = block_causal_mask(num_tokens=3, num_frames=3)
    x = torch.randn(2, mask.shape[-1], 404)

    att.train()(x, mask).sum().backward()
    with pytest.raises(AssertionError, match="fused kernel called"):
        att.eval()(x, mask)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_attention_matches_the_manual_computation_on_cuda(dtype):
    """Parity on the CUDA fused kernel, forward and backward.

    The CPU test above cannot reach this path: off CUDA, SDPA dispatches to its
    own math implementation, which is the very code this change replaced. So
    that test locks in the algebra and says nothing about the kernel the change
    exists to use.

    Two things make this test mean what it claims:

    * It runs inside an ``sdpa_kernel`` context with the math backend EXCLUDED,
      so reaching the assertions is itself proof a fused kernel ran. Without
      that, an ineligible shape would silently fall back to math and the test
      would pass while testing nothing. If no fused backend supports the shape,
      it skips and says so rather than quietly degrading.
    * TF32 is off for the duration, restored afterwards. Left on, the manual
      path's matmuls would run at a different precision from the kernel and the
      difference measured would be TF32, not the swap.

    Backward is covered because the kernel replaces the backward too: a
    gradient that drifted would move every plan while the forward looked
    perfect. Both paths take cloned leaf inputs and the same upstream gradient,
    so the comparison is of the two implementations and not of two random
    draws.

    TOLERANCES are measured, not derived. On an A100-SXM4-80GB this test prints

        float32   forward 2.3e-07   backward 4.3e-07
        bfloat16  forward 5.1e-03   backward 4.0e-03

    and the bounds below sit well above those. They are not a single-machine
    artefact: an L40S gives the same bfloat16 figures to four digits and
    differs only in the float32 backward (3.7e-07), so the bounds have slack
    against a change of GPU family as well as against noise. The test prints
    the numbers on every run, so a machine that disagrees can be read rather
    than guessed at. The bfloat16 figures are also the scale at which reduced
    precision itself operates -- four orders of magnitude above float32 --
    which is why the two dtypes cannot share a bound.
    """
    import torch
    from einops import rearrange
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from jepa_agent.models.predictors.vit import Attention, block_causal_mask

    torch.manual_seed(0)
    heads, dim, dim_head = 4, 404, 64
    att = Attention(dim=dim, heads=heads, dim_head=dim_head, dropout=0.1).cuda().eval()
    att = att.to(dtype)
    mask = block_causal_mask(num_tokens=3, num_frames=3, device=torch.device("cuda"))
    base = torch.randn(2, mask.shape[-1], dim, device="cuda", dtype=dtype)
    upstream = torch.randn_like(base)

    def manual(x):
        normed = att.norm(x)
        qkv = att.to_qkv(normed).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * att.scale
        # finfo.min rather than -inf, which is safe ONLY because a block-causal
        # row always has at least one allowed key: frame i attends to frame i.
        # On a fully masked row the two disagree -- a finite minimum gives a
        # uniform softmax where the kernel returns zero -- so this substitution
        # does not generalise to other masks.
        dots = dots.masked_fill(~mask, torch.finfo(dots.dtype).min)
        return att.to_out(
            rearrange(torch.matmul(torch.softmax(dots, dim=-1), v), "b h n d -> b n (h d)")
        )

    tf32_was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x_fused = base.clone().requires_grad_(True)
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out_fused = att(x_fused, mask)
        except RuntimeError as exc:  # pragma: no cover - hardware dependent
            pytest.skip(f"no fused SDPA backend for this shape/dtype, so nothing to test: {exc}")
        out_fused.backward(upstream)

        x_manual = base.clone().requires_grad_(True)
        out_manual = manual(x_manual)
        out_manual.backward(upstream)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_was

    # Both paths must actually have produced a gradient; a None here would mean
    # the backward never reached the input, which is a failure, not a pass.
    assert x_fused.grad is not None and x_manual.grad is not None

    scale = out_manual.abs().max().item()
    fwd = (out_fused - out_manual).abs().max().item() / scale
    grad_scale = x_manual.grad.abs().max().item()
    bwd = (x_fused.grad - x_manual.grad).abs().max().item() / grad_scale
    print(f"\n[{dtype}] relative forward {fwd:.3e}  relative backward {bwd:.3e}")

    limit = 1e-5 if dtype is torch.float32 else 5e-2
    assert fwd < limit, f"fused forward drifted from the manual path: {fwd:.3e}"
    assert bwd < limit, f"fused backward drifted from the manual path: {bwd:.3e}"

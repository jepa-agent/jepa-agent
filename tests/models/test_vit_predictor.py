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

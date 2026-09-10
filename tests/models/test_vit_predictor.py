import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models import Fusion  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor, generate_mask_matrix  # noqa: E402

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


def test_token_fusion_requires_matching_width():
    with pytest.raises(ValueError, match="TOKEN fusion"):
        make_predictor(fusion=Fusion.TOKEN, action_emb_dim=D_ACT)


def test_mask_is_block_causal():
    mask = generate_mask_matrix(2, 3)[0, 0]
    assert mask.shape == (6, 6)
    # frame i attends to patches of frames <= i
    assert torch.equal(mask[:2, :2], torch.ones(2, 2))
    assert torch.equal(mask[:2, 2:], torch.zeros(2, 4))
    assert torch.equal(mask[4:, :], torch.ones(2, 6))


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


def test_mask_not_in_state_dict():
    predictor = make_predictor()
    assert not any("causal_mask" in k for k in predictor.state_dict())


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

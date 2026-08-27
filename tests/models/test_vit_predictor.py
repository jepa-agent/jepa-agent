import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models.predictors.vit import ViTPredictor, generate_mask_matrix  # noqa: E402


def make_predictor(num_patches=4, num_frames=3, dim=16):
    return ViTPredictor(
        num_patches=num_patches,
        num_frames=num_frames,
        dim=dim,
        depth=2,
        heads=2,
        mlp_dim=32,
        dim_head=8,
    )


def test_runs_on_cpu():
    # The original hardcoded the causal mask to CUDA; CPU must work now.
    predictor = make_predictor()
    out = predictor(torch.randn(2, 3 * 4, 16))
    assert out.shape == (2, 12, 16)


def test_mask_is_block_causal():
    mask = generate_mask_matrix(2, 3)[0, 0]
    assert mask.shape == (6, 6)
    # frame i attends to patches of frames <= i
    assert torch.equal(mask[:2, :2], torch.ones(2, 2))
    assert torch.equal(mask[:2, 2:], torch.zeros(2, 4))
    assert torch.equal(mask[4:, :], torch.ones(2, 6))


def test_causality():
    """Perturbing a later frame must not change earlier frames' outputs."""
    torch.manual_seed(0)
    predictor = make_predictor().eval()
    x = torch.randn(1, 12, 16)
    y1 = predictor(x)
    x2 = x.clone()
    # Perturb one feature dim of the last frame's patches. A uniform shift
    # across all dims would be cancelled exactly by the first LayerNorm,
    # leaving only float noise to trip the inequality below.
    x2[:, 8:, 0] += 10.0
    y2 = predictor(x2)
    assert torch.allclose(y1[:, :8], y2[:, :8], atol=1e-6)
    assert not torch.allclose(y1[:, 8:], y2[:, 8:], atol=1e-6)


def test_two_predictors_coexist():
    # The original kept mask geometry in module-level globals: a second
    # instantiation corrupted the first. Both sizes must work in one process.
    small = make_predictor(num_patches=2, num_frames=2)
    large = make_predictor(num_patches=6, num_frames=4)
    assert small(torch.randn(1, 4, 16)).shape == (1, 4, 16)
    assert large(torch.randn(1, 24, 16)).shape == (1, 24, 16)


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

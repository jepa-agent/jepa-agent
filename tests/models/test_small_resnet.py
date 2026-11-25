import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models.encoders.resnet import SmallResNet  # noqa: E402


def test_avg_pool_forward_backward_at_128():
    model = SmallResNet(dim=24, pool="avg")
    frames = torch.randn(2, 3, 3, 128, 128, requires_grad=True)
    output = model(frames)
    assert output.shape == (2, 3, 1, 24)
    output.square().mean().backward()
    assert frames.grad is not None and torch.isfinite(frames.grad).all()
    assert frames.grad.abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_invalid_pool():
    with pytest.raises(ValueError, match="pool"):
        SmallResNet(pool="max")


def test_flatten_checkpoint_keeps_legacy_keys_and_loads_strictly():
    # Fixed keys of the original five downsampling ResBlocks and projection.
    expected = {
        f"rb{block}.{suffix}"
        for block in range(1, 6)
        for suffix in (
            "skip.1.weight",
            "skip.1.bias",
            "conv1.weight",
            "conv2.0.weight",
            "conv2.0.bias",
            "bn1.weight",
            "bn1.bias",
            "bn1.running_mean",
            "bn1.running_var",
            "bn1.num_batches_tracked",
            "bn2.weight",
            "bn2.bias",
            "bn2.running_mean",
            "bn2.running_var",
            "bn2.num_batches_tracked",
        )
    } | {f"projection.{layer}.{suffix}" for layer in (0, 2, 3) for suffix in ("weight", "bias")}
    state = SmallResNet(dim=24, pool="flatten").state_dict()
    assert set(state) == expected
    assert not any(key.startswith("pool.") for key in state)
    assert state["projection.0.weight"].shape == (512, 256 * 7 * 7)
    fresh = SmallResNet(dim=24, pool="flatten")
    fresh.load_state_dict(state, strict=True)
    for key, value in fresh.state_dict().items():
        assert torch.equal(value, state[key])

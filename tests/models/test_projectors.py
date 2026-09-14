"""Projector construction contracts: only the selected norm exists, every parameter trains."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from jepa_agent.models.checkpoint import load_component_state  # noqa: E402
from jepa_agent.models.encoders.projectors import ChannelProjector, GlobalProjector  # noqa: E402

CONV = [
    {"kernel_size": 3, "stride": 1, "padding": 1, "in_dim": 16, "out_dim": 12},
    {"kernel_size": 3, "stride": 1, "padding": 1, "in_dim": 12, "out_dim": 4},
]


def every_parameter_gets_a_gradient(module, x):
    module.train()
    module(x).sum().backward()
    return [n for n, p in module.named_parameters() if p.requires_grad and p.grad is None]


@pytest.mark.parametrize("norm_type", [None, "batch", "layer"])
def test_channel_projector_builds_only_the_selected_norm(norm_type):
    proj = ChannelProjector(in_dim=16, out_dim=4, norm_type=norm_type, conv_layers=CONV)
    assert hasattr(proj, "batch_norm_layers") == (norm_type == "batch")
    assert hasattr(proj, "layer_norm_layers") == (norm_type == "layer")
    assert proj(torch.randn(2, 16, 5, 5)).shape == (2, 25, 4)
    assert every_parameter_gets_a_gradient(proj, torch.randn(2, 16, 5, 5)) == []


def test_channel_projector_rejects_unknown_norm():
    with pytest.raises(ValueError, match="norm_type"):
        ChannelProjector(in_dim=16, out_dim=4, norm_type="instance", conv_layers=CONV)


def test_global_projector_every_parameter_gets_a_gradient():
    conv = [{"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 8, "out_dim": 8}]
    proj = GlobalProjector(in_dim=16, out_dim=4, hidden=8, pool_hw=1, conv_layers=conv)
    assert every_parameter_gets_a_gradient(proj, torch.randn(2, 16, 6, 6)) == []


class Owner(nn.Module):
    def __init__(self, norm_type):
        super().__init__()
        self.projector = ChannelProjector(
            in_dim=16, out_dim=4, norm_type=norm_type, conv_layers=CONV
        )


def test_loader_drops_the_stale_norm_stack_but_stays_strict():
    """Checkpoints from before the fix carry both norm stacks; only the unused one is dropped."""
    owner = Owner("layer")
    stale = dict(owner.state_dict())
    for i, cfg in enumerate(CONV):  # the BatchNorm stack an old checkpoint would carry
        stale[f"projector.batch_norm_layers.{i}.weight"] = torch.ones(cfg["out_dim"])
        stale[f"projector.batch_norm_layers.{i}.bias"] = torch.zeros(cfg["out_dim"])
        stale[f"projector.batch_norm_layers.{i}.running_mean"] = torch.zeros(cfg["out_dim"])
        stale[f"projector.batch_norm_layers.{i}.running_var"] = torch.ones(cfg["out_dim"])
        stale[f"projector.batch_norm_layers.{i}.num_batches_tracked"] = torch.tensor(0)
    load_component_state(owner, stale)  # no error, the live LayerNorm weights loaded
    assert torch.equal(
        owner.projector.layer_norm_layers[0].weight, stale["projector.layer_norm_layers.0.weight"]
    )

    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_component_state(owner, {**owner.state_dict(), "projector.extra.weight": torch.ones(1)})
    with pytest.raises(RuntimeError, match="Missing key"):
        load_component_state(
            owner, {k: v for k, v in owner.state_dict().items() if "conv" not in k}
        )

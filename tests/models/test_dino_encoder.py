"""DinoV2Encoder construction-time contracts (hub download stubbed out).

`build_jepa_wm` reads `encoder.latent_ndim` BEFORE any forward to size the
predictor's causal mask and positional embeddings, so `__init__` must already
report the runtime token layout — previously it was only finalized inside
`forward`, leaving a fresh dino_global predictor sized for the full patch grid
(the mask then degenerated silently).
"""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from jepa_agent.models.encoders.dino import DinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.projectors import (  # noqa: E402
    ChannelProjector,
    GlobalProjector,
)

CONV = {"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 384, "out_dim": 384}


class FakeDinoBackbone(nn.Module):
    num_features = 384
    patch_size = 14


@pytest.fixture(autouse=True)
def stub_torch_hub(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDinoBackbone())


def make_encoder(projector, projector_config):
    return DinoV2Encoder(
        name="dinov2_vits14",
        feature_key="x_norm_patchtokens",
        projector=projector,
        projector_config=projector_config,
    )


def test_global_projector_reports_one_token_at_init():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=1, conv_layers=[CONV])
    assert make_encoder("global", proj).latent_ndim == 1


def test_tiny_grid_global_projector_keeps_patch_layout():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=2, conv_layers=[CONV])
    assert make_encoder("global", proj).latent_ndim == 2


def test_channel_projector_keeps_patch_layout():
    proj = ChannelProjector(
        in_dim=384,
        out_dim=8,
        norm_type="layer",
        conv_layers=[{**CONV, "stride": 1, "out_dim": 8}],
    )
    assert make_encoder("channel", proj).latent_ndim == 2


def test_cls_token_is_global():
    enc = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_clstoken")
    assert enc.latent_ndim == 1

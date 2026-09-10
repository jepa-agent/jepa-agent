"""DinoV2Encoder construction-time contracts (hub download stubbed out).

`build_jepa_wm` reads `encoder.num_tokens` BEFORE any forward to size the
predictor's causal mask and positional embeddings, so `__init__` must already
report the runtime token layout.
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

    def forward_features(self, x):
        b, _, h, w = x.shape
        n = (h // self.patch_size) * (w // self.patch_size)
        return {
            "x_norm_patchtokens": torch.zeros(b, n, self.num_features),
            "x_norm_clstoken": torch.zeros(b, self.num_features),
        }


@pytest.fixture(autouse=True)
def stub_torch_hub(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDinoBackbone())


def make_encoder(projector="none", projector_config=None, image_size=224):
    return DinoV2Encoder(
        name="dinov2_vits14",
        feature_key="x_norm_patchtokens",
        projector=projector,
        projector_config=projector_config,
        image_size=image_size,
    )


def test_patch_tokens_follow_the_decoder_grid():
    enc = make_encoder()
    assert enc.num_tokens == (224 // 16) ** 2 == 196 and enc.emb_dim == 384
    assert enc.input_size == 14 * 14  # resized so the 14px patches tile a 14x14 grid
    out = enc(torch.rand(2, 3, 3, 224, 224))
    assert out.shape == (2, 3, 196, 384)


def test_global_projector_reports_one_token_at_init():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=1, conv_layers=[CONV])
    enc = make_encoder("global", proj)
    assert enc.num_tokens == 1
    assert enc(torch.rand(1, 2, 3, 224, 224)).shape == (1, 2, 1, 384)


def test_tiny_grid_global_projector_keeps_patch_layout():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=2, conv_layers=[CONV])
    assert make_encoder("global", proj).num_tokens == 4


def test_channel_projector_keeps_patch_layout_and_width():
    proj = ChannelProjector(
        in_dim=384,
        out_dim=8,
        norm_type="layer",
        conv_layers=[{**CONV, "stride": 1, "out_dim": 8}],
    )
    enc = make_encoder("channel", proj)
    assert enc.num_tokens == 196 and enc.emb_dim == 8
    assert enc(torch.rand(1, 1, 3, 224, 224)).shape == (1, 1, 196, 8)


def test_strided_channel_projector_shrinks_the_grid():
    proj = ChannelProjector(in_dim=384, out_dim=8, conv_layers=[{**CONV, "out_dim": 8}])
    assert make_encoder("channel", proj).num_tokens == 7**2


def test_cls_token_is_global():
    enc = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_clstoken")
    assert enc.num_tokens == 1
    assert enc(torch.rand(2, 2, 3, 224, 224)).shape == (2, 2, 1, 384)


def test_unknown_projector_fails_loud():
    with pytest.raises(ValueError, match="projector"):
        make_encoder("bogus")

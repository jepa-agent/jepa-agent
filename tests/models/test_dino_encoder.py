"""DinoV2Encoder / ProjectedDinoV2Encoder construction-time contracts (hub download stubbed).

`build_jepa_wm` reads `encoder.num_tokens` BEFORE any forward to size the
predictor's causal mask and positional embeddings, so `__init__` must already
report the runtime token layout.
"""

import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_module  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.models.build import build_jepa_wm  # noqa: E402
from jepa_agent.models.encoders.dino import DinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.dino_projected import ProjectedDinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.projectors import (  # noqa: E402
    ChannelProjector,
    GlobalProjector,
)

CONV = {"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 384, "out_dim": 384}


class FakeDinoBackbone(nn.Module):
    num_features = 384
    patch_size = 14

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))  # a frozen backbone still has parameters

    def forward_features(self, x):
        b, _, h, w = x.shape
        n = (h // self.patch_size) * (w // self.patch_size)
        tokens = torch.zeros(b, n, self.num_features) + self.weight
        return {"x_norm_patchtokens": tokens, "x_norm_clstoken": tokens[:, 0]}


@pytest.fixture(autouse=True)
def stub_torch_hub(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDinoBackbone())


def projected(projector, image_size=224):
    return ProjectedDinoV2Encoder(name="dinov2_vits14", projector=projector, image_size=image_size)


# --- the plain DINO-WM encoder --------------------------------------------------


def test_patch_tokens_follow_the_decoder_grid():
    enc = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens")
    assert enc.num_tokens == (224 // 16) ** 2 == 196 and enc.emb_dim == 384
    assert enc.input_size == 14 * 14  # resized so the 14px patches tile a 14x14 grid
    out = enc(torch.rand(2, 3, 3, 224, 224))
    assert out.shape == (2, 3, 196, 384)


def test_cls_token_is_global():
    enc = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_clstoken")
    assert enc.num_tokens == 1
    assert enc(torch.rand(2, 2, 3, 224, 224)).shape == (2, 2, 1, 384)


def test_backbone_is_frozen_and_takes_no_projector():
    enc = DinoV2Encoder(name="dinov2_vits14")
    assert not any(p.requires_grad for p in enc.parameters())
    with pytest.raises(ValueError, match="feature key"):
        DinoV2Encoder(name="dinov2_vits14", feature_key="bogus")
    with pytest.raises(TypeError):
        DinoV2Encoder(name="dinov2_vits14", projector="channel")  # type: ignore[call-arg]


# --- the projected encoders -------------------------------------------------------


def test_global_projector_reports_one_token_at_init():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=1, conv_layers=[CONV])
    enc = projected(proj)
    assert enc.num_tokens == 1
    assert enc(torch.rand(1, 2, 3, 224, 224)).shape == (1, 2, 1, 384)


def test_tiny_grid_global_projector_keeps_patch_layout():
    proj = GlobalProjector(in_dim=384, out_dim=384, hidden=384, pool_hw=2, conv_layers=[CONV])
    assert projected(proj).num_tokens == 4


def test_channel_projector_keeps_patch_layout_and_width():
    proj = ChannelProjector(
        in_dim=384,
        out_dim=8,
        norm_type="layer",
        conv_layers=[{**CONV, "stride": 1, "out_dim": 8}],
    )
    enc = projected(proj)
    assert enc.num_tokens == 196 and enc.emb_dim == 8
    assert enc(torch.rand(1, 1, 3, 224, 224)).shape == (1, 1, 196, 8)


def test_strided_channel_projector_shrinks_the_grid():
    proj = ChannelProjector(in_dim=384, out_dim=8, conv_layers=[{**CONV, "out_dim": 8}])
    assert projected(proj).num_tokens == 7**2


def test_projected_encoder_keeps_the_checkpoint_layout():
    """State-dict prefixes `base_model.` / `projector.` are what saved checkpoints carry."""
    proj = ChannelProjector(
        in_dim=384, out_dim=8, norm_type="layer", conv_layers=[{**CONV, "stride": 1, "out_dim": 8}]
    )
    enc = projected(proj)
    prefixes = {k.split(".")[0] for k in enc.state_dict()}
    assert prefixes == {"base_model", "projector"}
    assert not any(p.requires_grad for p in enc.base_model.parameters())
    assert all(p.requires_grad for p in enc.projector.parameters())


# --- the factory pairs projected encoders with decoders ---------------------------


def build(overrides):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+model=jepa_wm", *overrides])
    return build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_vqvae_decoder_inverts_the_channel_projector():
    wm = build(["model/encoder=dino_channel"])
    assert wm.heads["decoder"].proj_decoder is not None


def test_transposed_conv_decoder_ignores_the_projector():
    """Its signature has no projector_cfg, so the factory must not pass one."""
    wm = build(["model/encoder=dino_global", "model/head@model.heads.decoder=transposed_conv"])
    assert wm.encoder.visual.num_tokens == 1
    assert type(wm.heads["decoder"]).__name__ == "TransposedConvDecoder"

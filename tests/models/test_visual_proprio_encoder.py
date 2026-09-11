import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from jepa_agent.models import (  # noqa: E402
    Encoder,
    Fusion,
    Modality,
    ProprioceptiveEmbedding,
    VisualProprioEncoder,
)

B, T, P, D = 2, 4, 6, 8
D_PROPRIO = 3


class FakeVisual(Encoder):
    """Emits a fixed token grid so fusion round trips can be checked exactly."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens = tokens
        self.emb_dim = tokens.shape[-1]
        self.num_tokens = tokens.shape[2]
        self.dummy = nn.Linear(1, 1)

    def forward(self, x):
        return self.tokens


class FakeProprio(Encoder):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb
        self.emb_dim = emb.shape[-1]
        self.num_tokens = 1
        self.modalities = (Modality.PROPRIO,)
        self.dummy = nn.Linear(1, 1)

    def forward(self, x):
        return self.emb


def make_obs():
    return {"visual": torch.rand(B, T, 3, 8, 8), "proprio": torch.randn(B, T, 2)}


def test_broadcast_round_trip_with_repeat():
    visual, proprio = torch.randn(B, T, P, D), torch.randn(B, T, 1, D_PROPRIO)
    enc = VisualProprioEncoder(
        visual=FakeVisual(visual),
        proprio=FakeProprio(proprio),
        fusion=Fusion.BROADCAST,
        num_proprio_repeat=2,
    )
    assert enc.emb_dim == D + 2 * D_PROPRIO and enc.num_tokens == P
    z = enc(make_obs())
    assert z.shape == (B, T, P, D + 2 * D_PROPRIO)
    # every token carries the same two copies
    assert torch.equal(z[:, :, 0, D:], z[:, :, -1, D:])
    assert torch.equal(z[..., D : D + D_PROPRIO], z[..., D + D_PROPRIO :])
    split = enc.split(z)
    assert set(split) == {Modality.VISUAL, Modality.PROPRIO}
    assert torch.equal(split[Modality.VISUAL], visual)
    assert torch.equal(split[Modality.PROPRIO], proprio)


def test_token_round_trip():
    visual, proprio = torch.randn(B, T, P, D), torch.randn(B, T, 1, D)
    enc = VisualProprioEncoder(
        visual=FakeVisual(visual), proprio=FakeProprio(proprio), fusion=Fusion.TOKEN
    )
    assert enc.emb_dim == D and enc.num_tokens == P + 1
    z = enc(make_obs())
    assert z.shape == (B, T, P + 1, D)
    split = enc.split(z)
    assert torch.equal(split[Modality.VISUAL], visual)
    assert torch.equal(split[Modality.PROPRIO], proprio)


def test_token_fusion_requires_matching_widths():
    with pytest.raises(ValueError, match="TOKEN fusion"):
        VisualProprioEncoder(
            visual=FakeVisual(torch.randn(B, T, P, D)),
            proprio=FakeProprio(torch.randn(B, T, 1, D_PROPRIO)),
            fusion=Fusion.TOKEN,
        )


@pytest.mark.parametrize("fusion", [Fusion.BROADCAST, Fusion.TOKEN])
def test_no_proprio(fusion):
    visual = torch.randn(B, T, P, D)
    enc = VisualProprioEncoder(visual=FakeVisual(visual), proprio=None, fusion=fusion)
    assert enc.emb_dim == D and enc.num_tokens == P and not enc.has_proprio
    z = enc({"visual": torch.rand(B, T, 3, 8, 8)})
    assert torch.equal(z, visual)
    assert set(enc.split(z)) == {Modality.VISUAL}


def test_fusion_accepts_strings():
    enc = VisualProprioEncoder(visual=FakeVisual(torch.randn(B, T, P, D)), fusion="token")
    assert enc.fusion is Fusion.TOKEN


def test_single_stream_split_default_uses_modalities():
    enc = FakeProprio(torch.randn(B, T, 1, D))
    z = torch.randn(B, T, 1, D)
    assert enc.split(z) == {Modality.PROPRIO: z}
    assert FakeVisual(torch.randn(B, T, P, D)).split(z) == {Modality.VISUAL: z}


def test_fused_encoder_declares_the_streams_split_returns():
    visual, proprio = FakeVisual(torch.randn(B, T, P, D)), FakeProprio(torch.randn(B, T, 1, D))
    fused = VisualProprioEncoder(visual=visual, proprio=proprio)
    assert fused.modalities == (Modality.VISUAL, Modality.PROPRIO)
    assert tuple(fused.split(fused(make_obs()))) == fused.modalities
    assert VisualProprioEncoder(visual=visual).modalities == (Modality.VISUAL,)


def test_default_split_refuses_to_guess_a_fusion():
    class TwoStream(FakeVisual):
        modalities = (Modality.VISUAL, Modality.PROPRIO)

    with pytest.raises(NotImplementedError, match="override split"):
        TwoStream(torch.randn(B, T, P, D)).split(torch.randn(B, T, P, D))


def test_vector_encoders_emit_one_token_per_frame():
    enc = ProprioceptiveEmbedding(in_chans=5, emb_dim=D, modality="action")
    out = enc(torch.randn(B, T, 5))
    assert out.shape == (B, T, 1, D)
    assert enc.modalities == (Modality.ACTION,) and enc.num_tokens == 1


def test_resnet_spatial_tokens_follow_image_size():
    """The declared num_tokens is what the predictor's mask is sized from, so it
    must equal the runtime grid for the configured image size."""
    from jepa_agent.models.encoders import ResNetSpatial

    enc = ResNetSpatial(dim=8, image_size=32)
    assert enc.num_tokens == (32 // 16) ** 2 == 4
    out = enc(torch.rand(1, 2, 3, 32, 32))
    assert out.shape == (1, 2, enc.num_tokens, enc.emb_dim)

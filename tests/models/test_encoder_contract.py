"""The Encoder contract: single-stream split, the refusal to guess a fusion, and the
token counts encoders declare."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from jepa_agent.models import (  # noqa: E402
    Encoder,
    Modality,
    ProprioceptiveEmbedding,
)

B, T, P, D = 2, 4, 6, 8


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


def test_single_stream_split_default_uses_modalities():
    enc = FakeProprio(torch.randn(B, T, 1, D))
    z = torch.randn(B, T, 1, D)
    assert enc.split(z) == {Modality.PROPRIO: z}
    assert FakeVisual(torch.randn(B, T, P, D)).split(z) == {Modality.VISUAL: z}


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

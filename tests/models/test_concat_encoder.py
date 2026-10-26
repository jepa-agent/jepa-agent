"""ConcatEncoder and GridPool: token layout, routing of the channel parts, pooling."""

import pytest

torch = pytest.importorskip("torch")
from hydra import compose, initialize_config_module  # noqa: E402
from torch import nn  # noqa: E402
from training_helpers import stub_dino_hub  # noqa: E402

from jepa_agent.models import Encoder, Fusion, Modality  # noqa: E402
from jepa_agent.models.build import build_jepa_wm  # noqa: E402
from jepa_agent.models.encoders import ConcatEncoder, GridPool  # noqa: E402

B, T, H, W = 2, 3, 8, 8


class ChannelMean(Encoder):
    """A ``grid x grid`` layout of ``emb_dim``-wide tokens, all equal to the input's mean
    times ``scale``: routing and concatenation can be read off the values."""

    def __init__(self, grid: int = 4, emb_dim: int = 5, scale: float = 1.0) -> None:
        super().__init__()
        self.emb_dim, self.num_tokens, self.scale = emb_dim, grid * grid, scale
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, x):
        mean = x.mean(dim=(2, 3, 4), keepdim=True)[..., 0]  # (b, t, 1, 1)
        return (mean * self.scale * self.weight).expand(-1, -1, self.num_tokens, self.emb_dim)


class IndexGrid(Encoder):
    """Tokens whose value is their row-major index on a ``grid x grid`` layout."""

    def __init__(self, grid: int, emb_dim: int = 2) -> None:
        super().__init__()
        self.emb_dim, self.num_tokens = emb_dim, grid * grid

    def forward(self, x):
        index = torch.arange(self.num_tokens, dtype=torch.float32)[:, None]
        return index.expand(self.num_tokens, self.emb_dim).expand(x.shape[0], x.shape[1], -1, -1)


def frames(*values: float, channels=(3, 3)) -> torch.Tensor:
    """Each part filled with its value, stacked on the channel axis."""
    return torch.cat(
        [torch.full((B, T, c, H, W), v) for v, c in zip(values, channels, strict=True)], dim=2
    )


def test_shared_encoder_runs_every_part_and_is_registered_once():
    inner = ChannelMean()
    enc = ConcatEncoder(channels=[3, 3], encoder=inner)
    assert enc.num_tokens == 32 and enc.emb_dim == 5 and enc.modalities == (Modality.VISUAL,)
    assert enc.part_slices == [slice(0, 16), slice(16, 32)]
    z = enc(frames(0.25, 0.75))
    assert z.shape == (B, T, 32, 5)
    assert torch.allclose(z[:, :, enc.part_slices[0]], torch.tensor(0.25))
    assert torch.allclose(z[:, :, enc.part_slices[1]], torch.tensor(0.75))
    assert len(list(enc.parameters())) == 1 and list(enc.state_dict()) == ["encoders.0.weight"]


def test_encoders_per_part_take_their_own_channel_counts():
    enc = ConcatEncoder(
        channels=[3, 1], encoders=[ChannelMean(grid=4), ChannelMean(grid=2, scale=10.0)]
    )
    assert enc.num_tokens == 16 + 4 and enc.part_slices == [slice(0, 16), slice(16, 20)]
    z = enc(frames(0.5, 0.25, channels=(3, 1)))
    assert torch.allclose(z[:, :, :16], torch.tensor(0.5))
    assert torch.allclose(z[:, :, 16:], torch.tensor(2.5))


def test_any_number_of_parts_share_one_encoder():
    enc = ConcatEncoder(channels=[3, 3, 3], encoder=ChannelMean(grid=2))
    assert enc.num_tokens == 12 and enc.part_slices[2] == slice(8, 12)
    z = enc(frames(0.1, 0.2, 0.3, channels=(3, 3, 3)))
    assert [round(float(z[0, 0, s].mean().detach()), 3) for s in enc.part_slices] == [
        0.1,
        0.2,
        0.3,
    ]


def test_parts_may_pool_differently_around_one_backbone():
    backbone = IndexGrid(grid=4)
    enc = ConcatEncoder(channels=[3, 3], encoders=[backbone, GridPool(backbone, pool=2)])
    assert enc.part_slices == [slice(0, 16), slice(16, 20)]
    assert enc(frames(0.0, 0.0)).shape == (B, T, 20, 2)


def test_broadcast_concatenates_on_the_embedding_axis():
    enc = ConcatEncoder(
        channels=[3, 1],
        encoders=[ChannelMean(grid=4, emb_dim=5), ChannelMean(grid=4, emb_dim=2, scale=10.0)],
        fusion="broadcast",
    )
    assert enc.fusion is Fusion.BROADCAST and enc.num_tokens == 16 and enc.emb_dim == 7
    assert enc.part_slices == [slice(0, 5), slice(5, 7)]
    z = enc(frames(0.5, 0.25, channels=(3, 1)))
    assert z.shape == (B, T, 16, 7)
    assert torch.allclose(z[..., :5], torch.tensor(0.5)) and torch.allclose(
        z[..., 5:], torch.tensor(2.5)
    )


def test_broadcast_copies_a_one_token_part_onto_every_token():
    enc = ConcatEncoder(
        channels=[3, 3],
        encoders=[ChannelMean(grid=4), ChannelMean(grid=1, emb_dim=3)],
        fusion="broadcast",
    )
    assert enc.num_tokens == 16 and enc.emb_dim == 8
    z = enc(frames(0.5, 0.75))
    assert torch.allclose(z[..., 5:], torch.tensor(0.75))
    with pytest.raises(ValueError, match="one token count"):
        ConcatEncoder(
            channels=[3, 3], encoders=[ChannelMean(grid=4), ChannelMean(grid=2)], fusion="broadcast"
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channels": [3, 3]}, "one shared encoder"),
        (
            {"channels": [3, 3], "encoder": ChannelMean(), "encoders": [ChannelMean()] * 2},
            "one shared encoder",
        ),
        ({"channels": [3, 3], "encoders": [ChannelMean()]}, "1 encoders for 2 parts"),
        ({"channels": [3, 0], "encoder": ChannelMean()}, "positive"),
        (
            {"channels": [3, 3], "encoders": [ChannelMean(emb_dim=5), ChannelMean(emb_dim=6)]},
            "emb_dim",
        ),
    ],
)
def test_concat_rejects_inconsistent_parts(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ConcatEncoder(**kwargs)


def test_concat_checks_the_channel_count():
    enc = ConcatEncoder(channels=[3, 3], encoder=ChannelMean())
    with pytest.raises(ValueError, match="expected 6 channels"):
        enc(torch.zeros(B, T, 3, H, W))


def test_grid_pool_averages_each_window():
    pool = GridPool(IndexGrid(grid=4), pool=2)
    assert pool.num_tokens == 4 and pool.grid == 2 and pool.emb_dim == 2
    z = pool(torch.zeros(B, T, 3, H, W))
    # 4x4 row-major indices; the top-left 2x2 window holds 0, 1, 4, 5
    expected = torch.tensor([2.5, 4.5, 10.5, 12.5])
    assert torch.allclose(z[0, 0, :, 0], expected) and z.shape == (B, T, 4, 2)


class _Tokens(Encoder):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.emb_dim, self.num_tokens = 2, n

    def forward(self, x):
        return torch.zeros(x.shape[0], x.shape[1], self.num_tokens, self.emb_dim)


def test_grid_pool_needs_a_divisible_square_grid():
    with pytest.raises(ValueError, match="square"):
        GridPool(_Tokens(3), pool=1)
    with pytest.raises(ValueError, match="does not divide"):
        GridPool(IndexGrid(grid=4), pool=3)


def test_pooled_views_compose_from_config(monkeypatch):
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                "model/encoder=dino_2view_pool2",
                "model/head@model.heads.decoder=none",
                "model/objective=latent",
            ],
        )
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    visual = wm.encoder.visual
    assert isinstance(visual, ConcatEncoder) and isinstance(visual.encoders[0], GridPool)
    assert visual.num_tokens == 2 * 49 and visual.part_slices[1] == slice(49, 98)
    assert visual(torch.rand(1, 2, 6, 224, 224)).shape == (1, 2, 98, visual.emb_dim)

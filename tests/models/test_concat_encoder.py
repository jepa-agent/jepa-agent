"""ConcatEncoder and GridPool: parts from a dict or from channel slices, both fusions,
taking a latent apart again, the model's visual + proprio encoder, and pooling."""

import pytest

torch = pytest.importorskip("torch")
from einops import repeat  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402
from torch import nn  # noqa: E402
from training_helpers import stub_dino_hub  # noqa: E402

from jepa_agent.models import Encoder, Fusion, Modality  # noqa: E402
from jepa_agent.models.build import build_jepa_wm  # noqa: E402
from jepa_agent.models.encoders import ConcatEncoder, GridPool  # noqa: E402

B, T, H, W = 2, 3, 8, 8
P, D = 6, 8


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


class Fixed(Encoder):
    """Emits fixed tokens and owns one parameter, so state-dict keys can be checked."""

    def __init__(self, tokens, modality=Modality.VISUAL) -> None:
        super().__init__()
        self.tokens, self.emb_dim, self.num_tokens = tokens, tokens.shape[-1], tokens.shape[2]
        self.modalities = (Modality(modality),)
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.tokens + self.weight


def frames(*values: float, channels=(3, 3)):
    """Each part filled with its value, stacked on the channel axis."""
    return torch.cat(
        [torch.full((B, T, c, H, W), v) for v, c in zip(values, channels, strict=True)], dim=2
    )


OBS = {"visual": torch.zeros(1), "proprio": torch.zeros(1)}


# -- parts as channel slices ------------------------------------------------------------


def test_shared_encoder_runs_every_part_and_is_registered_once():
    enc = ConcatEncoder(channels={"side": 3, "wrist": 3}, encoder=ChannelMean())
    assert enc.num_tokens == 32 and enc.emb_dim == 5 and enc.modalities == (Modality.VISUAL,)
    assert enc.part_slices == {"side": slice(0, 16), "wrist": slice(16, 32)}
    z = enc(frames(0.25, 0.75))
    assert z.shape == (B, T, 32, 5)
    parts = enc.parts(z)
    assert torch.allclose(parts["side"], torch.tensor(0.25))
    assert torch.allclose(parts["wrist"], torch.tensor(0.75))
    assert list(enc.state_dict()) == ["encoder.weight"]
    # one modality: split gives the whole latent as the visual view
    assert torch.equal(enc.split(z)[Modality.VISUAL], z) and set(enc.split(z)) == {"visual"}


def test_encoders_per_part_take_their_own_channel_counts():
    enc = ConcatEncoder(
        {"rgb": ChannelMean(grid=4), "depth": ChannelMean(grid=2, scale=10.0)},
        channels={"rgb": 3, "depth": 1},
    )
    assert enc.num_tokens == 16 + 4 and enc.part_slices["depth"] == slice(16, 20)
    assert list(enc.state_dict()) == ["rgb.weight", "depth.weight"]
    z = enc(frames(0.5, 0.25, channels=(3, 1)))
    assert torch.allclose(z[:, :, :16], torch.tensor(0.5))
    assert torch.allclose(z[:, :, 16:], torch.tensor(2.5))


def test_any_number_of_parts_share_one_encoder():
    enc = ConcatEncoder(channels={"a": 3, "b": 3, "c": 3}, encoder=ChannelMean(grid=2))
    assert enc.num_tokens == 12 and enc.part_slices["c"] == slice(8, 12)
    z = enc(frames(0.1, 0.2, 0.3, channels=(3, 3, 3)))
    means = {
        name: round(float(part[0, 0].mean().detach()), 3) for name, part in enc.parts(z).items()
    }
    assert means == {"a": 0.1, "b": 0.2, "c": 0.3}


def test_parts_may_pool_differently_around_one_backbone():
    backbone = IndexGrid(grid=4)
    enc = ConcatEncoder(
        {"full": backbone, "pooled": GridPool(backbone, pool=2)}, channels={"full": 3, "pooled": 3}
    )
    assert enc.part_slices == {"full": slice(0, 16), "pooled": slice(16, 20)}
    assert enc(frames(0.0, 0.0)).shape == (B, T, 20, 2)


def test_broadcast_concatenates_on_the_embedding_axis():
    enc = ConcatEncoder(
        {
            "rgb": ChannelMean(grid=4, emb_dim=5),
            "depth": ChannelMean(grid=4, emb_dim=2, scale=10.0),
        },
        channels={"rgb": 3, "depth": 1},
        fusion="broadcast",
    )
    assert enc.fusion is Fusion.BROADCAST and enc.num_tokens == 16 and enc.emb_dim == 7
    assert enc.part_slices == {"rgb": slice(0, 5), "depth": slice(5, 7)}
    z = enc(frames(0.5, 0.25, channels=(3, 1)))
    assert z.shape == (B, T, 16, 7)
    assert torch.allclose(z[..., :5], torch.tensor(0.5))
    assert torch.allclose(z[..., 5:], torch.tensor(2.5))
    with pytest.raises(ValueError, match="one token count"):
        ConcatEncoder(
            {"a": ChannelMean(grid=4), "b": ChannelMean(grid=2)},
            channels={"a": 3, "b": 3},
            fusion="broadcast",
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channels": {"a": 3, "b": 3}}, "one shared encoder"),
        (
            {
                "encoders": {"a": ChannelMean(), "b": ChannelMean()},
                "encoder": ChannelMean(),
                "channels": {"a": 3, "b": 3},
            },
            "one shared encoder",
        ),
        ({"encoder": ChannelMean()}, "needs channels"),
        ({"encoders": {"a": ChannelMean()}, "channels": {"b": 3}}, "name the parts"),
        ({"channels": {"a": 3, "b": 0}, "encoder": ChannelMean()}, "positive"),
        ({"encoders": {"a": ChannelMean(emb_dim=5), "b": ChannelMean(emb_dim=6)}}, "emb_dim"),
        ({"encoders": {"a": ChannelMean()}, "repeats": {"b": 2}}, "name no part"),
        ({"encoders": {"a": ChannelMean()}, "repeats": {"a": 2}}, "does not repeat"),
        ({"encoders": {}}, "at least one part"),
    ],
)
def test_concat_rejects_inconsistent_parts(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ConcatEncoder(**kwargs)


def test_a_part_cannot_shadow_an_attribute():
    with pytest.raises(KeyError, match="fusion"):
        ConcatEncoder({"fusion": ChannelMean()})


def test_concat_checks_the_channel_count():
    enc = ConcatEncoder(channels={"side": 3, "wrist": 3}, encoder=ChannelMean())
    with pytest.raises(ValueError, match="expected 6 channels"):
        enc(torch.zeros(B, T, 3, H, W))


# -- parts as dict keys: the observation encoder -------------------------------------


def legacy(visual, proprio, fusion, repeat_n):
    """The former VisualProprioEncoder's forward, for comparison."""
    if fusion is Fusion.TOKEN:
        return torch.cat([visual, proprio], dim=2)
    z_p = repeat(proprio, "b t 1 d -> b t p d", p=visual.shape[2]).repeat(1, 1, 1, repeat_n)
    return torch.cat([visual, z_p], dim=3)


@pytest.mark.parametrize(
    ("fusion", "repeat_n", "d_p"), [("broadcast", 1, 3), ("broadcast", 2, 3), ("token", 1, D)]
)
def test_visual_and_proprio_fuse_as_the_former_observation_encoder(fusion, repeat_n, d_p):
    visual, proprio = torch.randn(B, T, P, D), torch.randn(B, T, 1, d_p)
    enc = ConcatEncoder(
        {"visual": Fixed(visual), "proprio": Fixed(proprio, Modality.PROPRIO)},
        fusion=fusion,
        repeats={"proprio": repeat_n} if fusion == "broadcast" else None,
    )
    assert enc.modalities == (Modality.VISUAL, Modality.PROPRIO)
    z = enc(OBS)
    assert torch.equal(z, legacy(visual, proprio, Fusion(fusion), repeat_n))
    split = enc.split(z)
    assert tuple(split) == enc.modalities
    assert torch.equal(split[Modality.VISUAL], visual)
    assert torch.equal(split[Modality.PROPRIO], proprio)
    assert list(enc.state_dict()) == ["visual.weight", "proprio.weight"]


def test_a_single_part_passes_its_latent_through():
    visual = torch.randn(B, T, P, D)
    enc = ConcatEncoder({"visual": Fixed(visual)}, fusion="broadcast")
    z = enc({"visual": torch.zeros(1)})
    assert torch.equal(z, visual) and set(enc.split(z)) == {Modality.VISUAL}


def test_a_nested_two_view_encoder_stays_one_visual_latent():
    views = ConcatEncoder(channels={"side": 3, "wrist": 3}, encoder=ChannelMean(grid=2, emb_dim=4))
    proprio = Fixed(torch.randn(B, T, 1, 3), Modality.PROPRIO)
    enc = ConcatEncoder({"visual": views, "proprio": proprio}, fusion="broadcast")
    z = enc({"visual": frames(0.25, 0.75), "proprio": torch.zeros(1)})
    assert z.shape == (B, T, 8, 4 + 3)
    split = enc.split(z)
    assert split[Modality.VISUAL].shape == (B, T, 8, 4)
    assert torch.allclose(views.parts(split[Modality.VISUAL])["wrist"], torch.tensor(0.75))
    assert list(enc.state_dict()) == ["visual.encoder.weight", "proprio.weight"]


def test_a_single_repeated_part_reports_its_repeated_width():
    visual = torch.randn(B, T, P, D)
    enc = ConcatEncoder({"visual": Fixed(visual)}, fusion="broadcast", repeats={"visual": 2})
    z = enc({"visual": torch.zeros(1)})
    assert enc.emb_dim == 2 * D and z.shape == (B, T, P, 2 * D)
    assert torch.equal(enc.parts(z)["visual"], visual) and torch.equal(z[..., D:], visual)


def test_broadcast_refuses_a_part_token_fused_over_modalities():
    mixed = ConcatEncoder(
        {
            "visual": Fixed(torch.zeros(B, T, 4, 2)),
            "proprio": Fixed(torch.zeros(B, T, 1, 2), modality=Modality.PROPRIO),
        },
        fusion="token",
    )
    with pytest.raises(ValueError, match="cannot take part 'robot'"):
        ConcatEncoder({"robot": mixed, "scene": Fixed(torch.zeros(B, T, 5, 2))}, fusion="broadcast")


def test_parts_of_one_modality_join_in_split():
    enc = ConcatEncoder(
        {"left": Fixed(torch.ones(B, T, 4, 2)), "right": Fixed(torch.zeros(B, T, 4, 3))},
        fusion="broadcast",
    )
    z = enc({"left": None, "right": None})
    assert torch.equal(enc.split(z)[Modality.VISUAL], z)


# -- pooling ---------------------------------------------------------------------------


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


def test_grid_pool_pools_one_modality():
    fused = ConcatEncoder(
        {
            "visual": IndexGrid(grid=4),
            "proprio": Fixed(torch.zeros(B, T, 1, 2), modality=Modality.PROPRIO),
        },
        fusion="broadcast",
    )
    with pytest.raises(ValueError, match="one modality"):
        GridPool(fused, pool=2)


# -- from config -----------------------------------------------------------------------


def test_the_two_view_model_composes_from_config(monkeypatch):
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+model=jepa_wm_2view"])
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    assert isinstance(wm.encoder, ConcatEncoder)
    assert wm.encoder.part_names == ("visual",)  # no proprio by default
    visual = wm.encoder.visual
    assert isinstance(visual, ConcatEncoder) and isinstance(visual.encoder, GridPool)
    assert visual.num_tokens == 2 * 49 and visual.part_slices["wrist"] == slice(49, 98)
    assert visual(torch.rand(1, 2, 6, 224, 224)).shape == (1, 2, 98, visual.emb_dim)


def test_a_pixel_decoder_on_two_views_fails_at_build(monkeypatch):
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config", overrides=["+model=jepa_wm", "model/encoder=dino_2view_pool2"]
        )
    with pytest.raises(ValueError, match="one square token grid, but the visual encoder emits 98"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_a_pixel_decoder_on_broadcast_views_fails_at_build(monkeypatch):
    """Broadcast parts keep one 7x7 grid, but each token carries both parts' features."""
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                "model/encoder=dino_2view_pool2",
                "model.encoder.fusion=broadcast",
            ],
        )
    with pytest.raises(ValueError, match=r"emits 49 tokens from the parts \['side', 'wrist'\]"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_repeats_in_the_visual_encoder_fail_at_build(monkeypatch):
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm_2view",
                "model.encoder.fusion=broadcast",
                "+model.encoder.repeats={wrist: 2}",
            ],
        )
    with pytest.raises(ValueError, match="keeps one copy of each part"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_nested_repeats_in_the_visual_encoder_fail_at_build(monkeypatch):
    """Each view through a ConcatEncoder that repeats it: the repeat sits one level down."""
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+model=jepa_wm_2view"])
    with open_dict(cfg):
        pooled = OmegaConf.to_container(cfg.model.encoder.encoder, resolve=True)
        cfg.model.encoder.encoder = {
            "_target_": "jepa_agent.models.encoders.ConcatEncoder",
            "channels": {"view": 3},
            "fusion": "broadcast",
            "repeats": {"view": 2},
            "encoder": pooled,
        }
    with pytest.raises(ValueError, match="keeps one copy of each part"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_a_pixel_decoder_on_a_square_count_of_views_fails_at_build(monkeypatch):
    """Four pooled views give 4 x 49 = 196 = 14^2 tokens, a square count but four grids."""
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+model=jepa_wm",
                "model/encoder=dino_2view_pool2",
                "+model.encoder.channels.top=3",
                "+model.encoder.channels.front=3",
            ],
        )
    with pytest.raises(ValueError, match=r"emits 196 tokens from the parts \['side', 'wrist'"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)

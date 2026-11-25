"""ConcatEncoder and GridPool: parts from a dict or from channel slices, both fusions,
taking a latent apart again, the model's visual + proprio encoder, pooling, the token
grids they record, and the pixel decoders' checks on them."""

import pytest

torch = pytest.importorskip("torch")
from einops import repeat  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402
from torch import nn  # noqa: E402
from training_helpers import stub_dino_hub  # noqa: E402

from jepa_agent.models import Encoder, Fusion, Modality  # noqa: E402
from jepa_agent.models.build import build_jepa_wm, decoded_views  # noqa: E402
from jepa_agent.models.encoders import ConcatEncoder, GridPool  # noqa: E402
from jepa_agent.models.encoders.concat import token_grids  # noqa: E402
from jepa_agent.models.heads import TransposedConvDecoder, VQVAEDecoder  # noqa: E402
from jepa_agent.models.heads.views import ViewsDecoder, tile_views  # noqa: E402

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


def test_concat_refuses_the_other_input_kind():
    by_key = ConcatEncoder({"visual": ChannelMean()})
    with pytest.raises(TypeError, match=r"over \['visual'\] takes a dict keyed by part"):
        by_key(frames(0.5, channels=(3,)))
    by_channel = ConcatEncoder(channels={"side": 3, "wrist": 3}, encoder=ChannelMean())
    with pytest.raises(TypeError, match="takes one tensor, got a dict"):
        by_channel({"side": frames(0.5, channels=(3,))})


def test_a_channel_slice_cannot_be_a_concat_over_dict_keys():
    by_key = ConcatEncoder({"a": ChannelMean(), "b": ChannelMean()})
    with pytest.raises(ValueError, match="part 'views' is a channel slice"):
        ConcatEncoder({"views": by_key}, channels={"views": 6})


# -- parts as dict keys: the observation encoder -------------------------------------


def legacy(visual, proprio, fusion):
    """The former VisualProprioEncoder's forward (num_proprio_repeat=1), for comparison."""
    if fusion is Fusion.TOKEN:
        return torch.cat([visual, proprio], dim=2)
    return torch.cat([visual, repeat(proprio, "b t 1 d -> b t p d", p=visual.shape[2])], dim=3)


@pytest.mark.parametrize(("fusion", "d_p"), [("broadcast", 3), ("token", D)])
def test_visual_and_proprio_fuse_as_the_former_observation_encoder(fusion, d_p):
    visual, proprio = torch.randn(B, T, P, D), torch.randn(B, T, 1, d_p)
    enc = ConcatEncoder(
        {"visual": Fixed(visual), "proprio": Fixed(proprio, Modality.PROPRIO)}, fusion=fusion
    )
    assert enc.modalities == (Modality.VISUAL, Modality.PROPRIO)
    z = enc(OBS)
    assert torch.equal(z, legacy(visual, proprio, Fusion(fusion)))
    split = enc.split(z)
    assert tuple(split) == enc.modalities
    assert torch.equal(split[Modality.VISUAL], visual)
    assert torch.equal(split[Modality.PROPRIO], proprio)
    assert list(enc.state_dict()) == ["visual.weight", "proprio.weight"]


@pytest.mark.parametrize("fusion", ["broadcast", "token"])
def test_a_single_part_passes_its_latent_through(fusion):
    visual = torch.randn(B, T, 4, D)
    enc = ConcatEncoder({"visual": Fixed(visual)}, fusion=fusion)
    assert (enc.num_tokens, enc.emb_dim, enc.grids) == (4, D, (4,))
    z = enc({"visual": torch.zeros(1)})
    assert torch.equal(z, visual) and set(enc.split(z)) == {Modality.VISUAL}
    assert torch.equal(enc.parts(z)["visual"], visual)
    views = ConcatEncoder(channels={"rgb": 3}, encoder=ChannelMean(grid=2), fusion=fusion)
    assert (views.num_tokens, views.grids) == (4, (4,))
    assert torch.allclose(views(frames(0.5, channels=(3,))), torch.tensor(0.5))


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


def test_broadcast_refuses_a_part_token_fused_over_modalities():
    mixed = ConcatEncoder(
        {
            "visual": Fixed(torch.zeros(B, T, 4, 2)),
            "proprio": Fixed(torch.zeros(B, T, 1, 2), modality=Modality.PROPRIO),
        },
        fusion="token",
    )
    with pytest.raises(ValueError, match=r"visual latents .* \[4, 5\] tokens, not 5 or 1"):
        ConcatEncoder({"robot": mixed, "scene": Fixed(torch.zeros(B, T, 5, 2))}, fusion="broadcast")


def test_token_fusion_refuses_parts_whose_visual_widths_differ():
    """Both parts are 8 wide, but their visual latents are 3 and 5 wide."""

    def part(d_v: int) -> ConcatEncoder:
        return ConcatEncoder(
            {
                "visual": Fixed(torch.zeros(B, T, 4, d_v)),
                "proprio": Fixed(torch.zeros(B, T, 1, 8 - d_v), modality=Modality.PROPRIO),
            },
            fusion="broadcast",
        )

    with pytest.raises(ValueError, match=r"stacks the visual latents .* widths differ: \[3, 5\]"):
        ConcatEncoder({"a": part(3), "b": part(5)}, fusion="token")


def test_one_token_parts_of_a_modality_stay_one_token_in_split():
    enc = ConcatEncoder(
        {
            "a": Fixed(torch.ones(B, T, 1, 2)),
            "b": Fixed(torch.zeros(B, T, 1, 3)),
            "proprio": Fixed(torch.zeros(B, T, 4, 1), modality=Modality.PROPRIO),
        },
        fusion="broadcast",
    )
    z = enc({"a": None, "b": None, "proprio": None})
    assert z.shape == (B, T, 4, 6)
    assert enc.split(z)[Modality.VISUAL].shape == (B, T, 1, 5)
    assert enc.split_layout[Modality.VISUAL] == (1, 5)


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


def test_grid_pool_refuses_views_that_follow_one_another():
    """Four 2x2 views joined by token are 16 tokens, a square count but four grids."""
    views = ConcatEncoder(channels={"a": 3, "b": 3, "c": 3, "d": 3}, encoder=IndexGrid(grid=2))
    with pytest.raises(ValueError, match="pool each part"):
        GridPool(views, pool=2)


def test_grid_pool_refuses_views_behind_any_wrapper():
    views = ConcatEncoder(channels={"a": 3, "b": 3, "c": 3, "d": 3}, encoder=IndexGrid(grid=2))
    with pytest.raises(ValueError, match="pool each part"):
        GridPool(ConcatEncoder({"all": views}, channels={"all": 12}), pool=2)
    # a one-token part broadcast onto the views keeps their four grids
    glob = Fixed(torch.zeros(B, T, 1, 3))
    beside = ConcatEncoder(
        {"views": views, "glob": glob}, channels={"views": 12, "glob": 3}, fusion="broadcast"
    )
    assert beside.num_tokens == 16 and beside.grids == (4, 4, 4, 4)
    with pytest.raises(ValueError, match="pool each part"):
        GridPool(beside, pool=2)


def test_grid_pool_refuses_a_concat_over_dict_keys():
    with pytest.raises(ValueError, match="takes a dict keyed by"):
        GridPool(ConcatEncoder({"visual": IndexGrid(grid=4)}), pool=2)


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


# -- token grids -----------------------------------------------------------------------


def test_token_grids_of_plain_encoders_and_grid_pool():
    assert token_grids(IndexGrid(grid=4)) == (16,)
    assert token_grids(_Tokens(1)) == (1,)  # one token is a 1x1 grid
    assert token_grids(_Tokens(6)) == ()
    assert token_grids(GridPool(IndexGrid(grid=4), pool=2)) == (4,)


def test_token_fusion_puts_the_grids_one_after_another():
    views = ConcatEncoder(channels={"a": 3, "b": 3}, encoder=IndexGrid(grid=2))
    assert views.grids == (4, 4)
    mixed = ConcatEncoder(
        {"full": IndexGrid(grid=4), "pooled": GridPool(IndexGrid(grid=4), pool=2)},
        channels={"full": 3, "pooled": 3},
    )
    assert mixed.grids == (16, 4)
    nested = ConcatEncoder(
        {"pair": views, "top": IndexGrid(grid=2)}, channels={"pair": 6, "top": 3}
    )
    assert nested.grids == (4, 4, 4)
    ragged = ConcatEncoder({"a": IndexGrid(grid=2), "b": _Tokens(6)}, channels={"a": 3, "b": 3})
    assert ragged.grids == ()  # a part that is no square grid


def test_broadcast_fusion_keeps_the_shared_grids():
    side_by_side = ConcatEncoder(
        channels={"a": 3, "b": 3}, encoder=IndexGrid(grid=2), fusion="broadcast"
    )
    assert side_by_side.grids == (4,)
    one_token = ConcatEncoder(
        {"a": _Tokens(1), "b": _Tokens(1)}, channels={"a": 3, "b": 3}, fusion="broadcast"
    )
    assert one_token.grids == (1,)
    views = ConcatEncoder(channels={"a": 3, "b": 3}, encoder=IndexGrid(grid=2))
    clash = ConcatEncoder(
        {"views": views, "grid": _Tokens(8)}, channels={"views": 6, "grid": 3}, fusion="broadcast"
    )
    assert clash.grids == ()  # two 2x2 grids beside 8 tokens that are not square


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


def two_view_cfg(*overrides: str):
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(
            config_name="config",
            overrides=["+model=jepa_wm", "model/encoder=dino_2view_pool2", *overrides],
        )


def test_a_pixel_decoder_decodes_each_view(monkeypatch):
    stub_dino_hub(monkeypatch)
    wm = build_jepa_wm(two_view_cfg().model, action_dim=2, proprio_dim=2)
    decoder = wm.heads["decoder"]
    assert isinstance(decoder, ViewsDecoder) and decoder.views == 2
    z = wm.encode({"visual": torch.rand(1, 1, 6, 224, 224), "proprio": torch.zeros(1, 1, 2)})
    frames = wm.decode(z)
    assert frames.shape == (1, 1, 6, 224, 224)
    # moving the wrist tokens (49 onwards, visual features) changes the wrist channels alone
    assert isinstance(wm.encoder, ConcatEncoder)
    moved = z.clone()
    moved[:, :, 49:, wm.encoder.part_slices[Modality.VISUAL]] += 1
    again = wm.decode(moved)
    assert torch.equal(again[:, :, :3], frames[:, :, :3])
    assert not torch.equal(again[:, :, 3:], frames[:, :, 3:])


def test_a_pixel_decoder_decodes_any_number_of_views(monkeypatch):
    """Four pooled views give 4 x 49 = 196 = 14^2 tokens: four grids, decoded one by one."""
    stub_dino_hub(monkeypatch)
    cfg = two_view_cfg("+model.encoder.channels.top=3", "+model.encoder.channels.front=3")
    decoder = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2).heads["decoder"]
    assert isinstance(decoder, ViewsDecoder) and decoder.views == 4


def test_a_pixel_decoder_on_broadcast_views_fails_at_build(monkeypatch):
    """Broadcast views share one 7x7 grid: each token carries both views' features."""
    stub_dino_hub(monkeypatch)
    cfg = two_view_cfg("model.encoder.fusion=broadcast")
    with pytest.raises(ValueError, match=r"\['side', 'wrist'\] \(broadcast\) reads 6 channels"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_a_pixel_decoder_on_views_other_than_rgb_fails_at_build(monkeypatch):
    stub_dino_hub(monkeypatch)
    cfg = two_view_cfg("model.encoder.channels.side=1", "model.encoder.channels.wrist=1")
    with pytest.raises(ValueError, match="DinoV2Encoder reads 1 channels into 1 token grids"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


@pytest.mark.parametrize(
    "visual",
    [
        ConcatEncoder(channels={"depth": 1}, encoder=IndexGrid(grid=4)),
        ConcatEncoder(channels={"depth": 1}, encoder=GridPool(IndexGrid(grid=4), pool=2)),
        ConcatEncoder(channels={"rgbd": 4}, encoder=GridPool(IndexGrid(grid=4), pool=2)),
        GridPool(ConcatEncoder(channels={"rgbd": 4}, encoder=IndexGrid(grid=4)), pool=2),
        # six channels for two grids, but neither view is RGB
        ConcatEncoder({"a": IndexGrid(grid=2), "b": IndexGrid(grid=2)}, channels={"a": 4, "b": 2}),
        GridPool(
            ConcatEncoder(channels={"a": 3, "b": 3}, encoder=IndexGrid(grid=4), fusion="broadcast"),
            pool=2,
        ),
    ],
)
def test_a_pixel_decoder_checks_the_channels_at_every_split(visual):
    with pytest.raises(ValueError, match="one RGB view"):
        decoded_views(visual)


def test_a_pixel_decoder_reads_square_grids_of_one_size():
    with pytest.raises(ValueError, match="square token grids"):
        decoded_views(_Tokens(6))
    mixed = ConcatEncoder(
        {"full": IndexGrid(grid=4), "pooled": GridPool(IndexGrid(grid=4), pool=2)},
        channels={"full": 3, "pooled": 3},
    )
    with pytest.raises(ValueError, match=r"views of one size.*\[16, 4\]"):
        decoded_views(mixed)


def test_a_pixel_decoder_counts_the_views_of_nested_splits():
    assert decoded_views(IndexGrid(grid=4)) == 1
    assert decoded_views(ConcatEncoder(channels={"rgb": 3}, encoder=IndexGrid(grid=4))) == 1
    pair = ConcatEncoder(channels={"a": 3, "b": 3}, encoder=GridPool(IndexGrid(grid=4), pool=2))
    assert decoded_views(pair) == 2
    nested = ConcatEncoder({"pair": pair, "top": IndexGrid(grid=2)}, channels={"pair": 6, "top": 3})
    assert decoded_views(nested) == 3


def test_a_single_token_decoder_on_a_token_grid_fails_at_build(monkeypatch):
    stub_dino_hub(monkeypatch)
    cfg = two_view_cfg("model/head@model.heads.decoder=transposed_conv")
    with pytest.raises(ValueError, match="decodes one token per frame, got 49"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_a_visual_concat_over_dict_keys_fails_at_build(monkeypatch):
    """The visual encoder receives the frames as one tensor, with or without a decoder."""
    stub_dino_hub(monkeypatch)
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+model=jepa_wm_2view"])
    with open_dict(cfg):
        cfg.model.encoder = {
            "_target_": "jepa_agent.models.encoders.ConcatEncoder",
            "encoders": {"side": cfg.model.encoder.encoder},
        }
    with pytest.raises(ValueError, match=r"over the parts \['side'\] of a dict"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


# -- decoders --------------------------------------------------------------------------


def test_each_decoder_checks_the_tokens_it_reads():
    tconv = TransposedConvDecoder(observation_shape=(3, 8, 8), emb_dim=4, depth=1)
    tconv.check_tokens(1)
    with pytest.raises(ValueError, match="one token per frame, got 4"):
        tconv.check_tokens(4)
    grid = VQVAEDecoder(channel=4, n_res_block=1, n_res_channel=2, emb_dim=4)
    grid.check_tokens(49)
    with pytest.raises(ValueError, match="square token grid, got 50"):
        grid.check_tokens(50)
    views = ViewsDecoder(grid, 2)
    views.check_tokens(98)
    with pytest.raises(ValueError, match="2 equal views, got 99"):
        views.check_tokens(99)
    with pytest.raises(ValueError, match="square token grid, got 50"):
        views.check_tokens(100)


def test_views_decoder_refuses_tokens_that_do_not_split_evenly():
    views = ViewsDecoder(TransposedConvDecoder(observation_shape=(3, 8, 8), emb_dim=4, depth=1), 3)
    with pytest.raises(RuntimeError, match="unflatten"):
        views({Modality.VISUAL: torch.zeros(1, 1, 4, 4)})
    frames3 = views({Modality.VISUAL: torch.zeros(1, 1, 3, 4)})
    assert frames3.shape == (1, 1, 9, 8, 8)


def test_tile_views_lays_views_side_by_side():
    side, wrist = torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4)
    tiled = tile_views(torch.cat([side, wrist], dim=1))
    assert tiled.shape == (2, 3, 4, 8)
    assert torch.equal(tiled[..., :4], side) and torch.equal(tiled[..., 4:], wrist)
    assert tile_views(side) is side


def test_a_channel_part_must_be_as_wide_as_its_encoder_splits():
    pair = ConcatEncoder(channels={"a": 3, "b": 3}, encoder=IndexGrid(grid=2))
    with pytest.raises(ValueError, match="'left' is 3 channels, but its encoder splits 6"):
        ConcatEncoder(channels={"left": 3, "right": 9}, encoders={"left": pair, "right": pair})
    wide = ConcatEncoder(channels={"rgbd": 6}, encoder=IndexGrid(grid=2))
    with pytest.raises(ValueError, match="is 9 channels, but its encoder splits 6"):
        ConcatEncoder(channels={"x": 9}, encoder=GridPool(wide, pool=1))  # through the pool
    ConcatEncoder(channels={"left": 6, "right": 6}, encoders={"left": pair, "right": pair})

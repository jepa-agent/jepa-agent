"""Frame caches and latent caches over tiny point-maze and two-room collections: a frame cache holds
exactly the decoded frames, a latent cache the frozen backbone's tokens of the frames a
dataset serves, and the encoder maps cached tokens to what it computes from frames; both
are refused when they no longer match the split or the run."""

import json
import pickle
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
pytest.importorskip("pyarrow.parquet")

from omegaconf import OmegaConf  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.data.collection import (  # noqa: E402
    CollectionWriter,
    Episode,
    load_collection_slice_train_val,
)
from jepa_agent.data.envs.point_maze import load_point_maze_slice_train_val  # noqa: E402
from jepa_agent.data.envs.tworoom import load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.data.frame_cache import FrameCache, frame_cache_dir, write_frame_cache  # noqa: E402
from jepa_agent.data.latent_cache import (  # noqa: E402
    LatentCache,
    cache_dir,
    check_latent_meta,
    require_frames,
    write_latent_cache,
)
from jepa_agent.data.lerobot import LeRobotV3Reader, convert_frames  # noqa: E402
from jepa_agent.data.transforms import default_transform  # noqa: E402
from jepa_agent.models.base import VISUAL_LATENT, Encoder  # noqa: E402
from jepa_agent.models.encoders.dino import DinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.dino_projected import ProjectedDinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.projectors import ChannelProjector  # noqa: E402
from jepa_agent.models.encoders.visual_proprio import VisualProprioEncoder  # noqa: E402
from jepa_agent.training.train_jepa_wm import Trainer  # noqa: E402

N, T, H = 4, 9, 16
SEQ = [9, 7, 9, 6]
IMG = 32  # model input: a 2x2 patch grid (IMG // 16) of 14 px patches
WIDTH = 6
TRANSFORM = {"_target_": "jepa_agent.data.transforms.default_transform", "img_size": IMG}


class FrameBackbone(nn.Module):
    """Stands in for the torch.hub DINOv2 model: patch tokens that depend on the frame (a
    frozen linear map of each patch's channel means) and their mean as the CLS token."""

    num_features = WIDTH
    patch_size = 14

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, WIDTH)

    def forward_features(self, x):
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p).mean(dim=(-2, -1))  # (n, 3, gh, gw)
        tokens = self.proj(patches.flatten(2).transpose(1, 2))  # (n, gh * gw, WIDTH)
        return {"x_norm_patchtokens": tokens, "x_norm_clstoken": tokens.mean(1)}


@pytest.fixture(autouse=True)
def frame_backbone(monkeypatch):
    torch.manual_seed(0)
    backbone = FrameBackbone()
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: backbone)


def dino(feature_key="x_norm_patchtokens"):
    return DinoV2Encoder(name="toy", feature_key=feature_key, image_size=IMG)


def projected():
    conv = {"kernel_size": 1, "stride": 1, "padding": 0, "in_dim": WIDTH, "out_dim": 3}
    projector = ChannelProjector(in_dim=WIDTH, out_dim=3, conv_layers=[conv])
    return ProjectedDinoV2Encoder(name="toy", projector=projector, image_size=IMG)


class Collection(NamedTuple):
    root: Path
    loader: Callable[..., Any]

    def load(self, **kwargs: Any) -> Any:
        np.random.seed(0)  # noqa: NPY002 -- the slicer permutes its windows with the global RNG
        kwargs.setdefault("n_rollout", None)
        return self.loader(
            default_transform(IMG),
            data_path=str(self.root),
            num_hist=2,
            num_pred=1,
            frameskip=2,
            **kwargs,
        )


def point_maze_source(src: Path, g: Any) -> None:
    """Point-maze layout: per-episode lengths, HWC frames."""
    torch.save(torch.randn(N, T, 4, generator=g).double(), src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.tensor(SEQ), src / "seq_lengths.pth")
    for e, n in enumerate(SEQ):
        frames = torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


def tworoom_source(src: Path, g: Any) -> None:
    """Two-room layout: no lengths, CHW frames, one frame more than states and actions."""
    torch.save(torch.rand(N, T, 2, generator=g) + 30, src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 20, src / "door_locations.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 40, src / "wall_locations.pth")
    for e in range(N):
        frames = torch.randint(0, 256, (T + 1, 3, H, H), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


SOURCES = {
    "point_maze": (point_maze_source, load_point_maze_slice_train_val),
    "tworoom": (tworoom_source, load_tworoom_slice_train_val),
}


@pytest.fixture(scope="module", params=sorted(SOURCES))
def collection(request, tmp_path_factory) -> Collection:
    """A collection in LeRobot v3.0 (train and val), with a frame cache and a latent cache
    (``toy``, one shard per episode) beside each split, built from its loader's datasets."""
    write_source, loader = SOURCES[request.param]
    src = tmp_path_factory.mktemp("src")
    (src / "obses").mkdir()
    write_source(src, torch.Generator().manual_seed(3))
    out = tmp_path_factory.mktemp("v3") / "v3"
    convert_frames(src, out, fps=10, task="reach", robot_type="sim", split_ratio=0.5)
    c = Collection(out, loader)
    torch.manual_seed(0)
    hub = FrameBackbone()
    torch.hub.load, saved = (lambda *a, **k: hub), torch.hub.load  # module scope: no monkeypatch
    try:
        _, trajs = c.load()
        for dset in trajs.values():
            reader = dset.readers[0]
            write_frame_cache(reader)
            # "toy": every episode its own shard; "toy_shard": all episodes in one shard
            for name, shard_bytes in (("toy", 1), ("toy_shard", 4e9)):
                write_latent_cache(
                    dset,
                    reader,
                    dino(),
                    cache_dir(reader.root, name),
                    meta={"transform": TRANSFORM, "mixed_precision": "no"},
                    device="cpu",
                    num_workers=0,
                    shard_bytes=shard_bytes,
                )
    finally:
        torch.hub.load = saved
    return c


# -- frame caches ---------------------------------------------------------------------


def test_the_frame_cache_holds_exactly_the_decoded_frames(collection):
    for split in ("train", "val"):
        decoded, cached = (
            LeRobotV3Reader(collection.root / split),
            LeRobotV3Reader(collection.root / split),
        )
        cached.attach_frame_cache()
        for episode, n in enumerate(decoded.episode_lengths):
            every = list(range(n))
            assert torch.equal(cached.frames(episode, every), decoded.frames(episode, every))
            picked = [n - 1, 0, n // 2]  # any order, as a window reader asks
            assert torch.equal(cached.frames(episode, picked), decoded.frames(episode, picked))
    meta = json.loads((frame_cache_dir(collection.root / "train") / "meta.json").read_text())
    assert meta["shape"] == [H, H, 3] and meta["dtype"] == "uint8" and meta["videos"]


def test_a_dataset_on_the_frame_cache_serves_the_same_windows(collection):
    (plain, _), (cached, trajs) = collection.load(), collection.load(frame_cache=True)
    assert trajs["train"].readers[0].frame_cache is not None
    for split in ("train", "valid"):
        assert len(plain[split]) == len(cached[split])
        for i in range(len(plain[split])):
            (obs_a, act_a, st_a), (obs_b, act_b, st_b) = plain[split][i], cached[split][i]
            assert obs_a.keys() == obs_b.keys() == {"visual", "proprio"}
            for k in obs_a:
                assert torch.equal(obs_a[k], obs_b[k])
            assert torch.equal(act_a, act_b) and torch.equal(st_a, st_b)


def test_a_frame_cache_pickles_without_its_descriptor_and_refuses_other_episodes(collection):
    reader = LeRobotV3Reader(collection.root / "train")
    cache = FrameCache.open(reader.root, reader.episode_lengths, reader.episode_fingerprint())
    first = cache.rows(0, [0])
    clone = pickle.loads(pickle.dumps(cache))  # into a data-loader worker
    assert clone._frames._fd is None and torch.equal(clone.rows(0, [0]), first)
    with pytest.raises(ValueError, match="other episodes"):
        FrameCache.open(reader.root, [1, 2], reader.episode_fingerprint())
    with pytest.raises(ValueError, match="other episodes"):  # same lengths, other episodes
        FrameCache.open(reader.root, reader.episode_lengths, "0" * 64)


# -- latent caches --------------------------------------------------------------------


def test_the_latent_cache_holds_the_backbone_tokens_of_the_served_frames(collection):
    _, trajs = collection.load()
    enc = dino()
    for split, name in (("train", "train"), ("valid", "val")):
        dset = trajs[split]
        reader = LeRobotV3Reader(collection.root / name)
        cache = LatentCache.open(
            reader.root, "toy", reader.valid_counts, reader.episode_fingerprint()
        )
        assert len(cache.meta["shards"]) == len(dset) > 1  # one shard per episode, read across
        for e in range(len(dset)):
            frames = list(range(dset.get_seq_length(e)))
            with torch.no_grad():
                want = enc.frozen_features(dset.load_visual_frames(e, frames)[None])[0]
            got = cache.rows(e, frames[::-1])
            assert got.dtype == torch.float16 and got.shape == want.shape
            torch.testing.assert_close(got.float(), want.flip(0), atol=2e-3, rtol=2e-3)
    meta = json.loads((cache_dir(collection.root / "train", "toy") / "meta.json").read_text())
    assert meta["encoder"] == enc.cache_identity() and meta["transform"] == TRANSFORM
    assert meta["shape"] == [sum(LeRobotV3Reader(collection.root / "train").valid_counts), 4, WIDTH]


def assert_same_items(plain: Any, cached: Any) -> None:
    """Every item of ``cached`` (reading latents) holds the backbone's tokens of the frames
    the same item of ``plain`` holds, with the same proprio, actions and states: windows
    (slicer, frameskip) and whole episodes alike."""
    enc = dino()
    assert len(plain) == len(cached) > 0
    for i in range(len(plain)):
        a, b = plain[i], cached[i]
        obs_a, obs_b = a[0], b[0]
        assert obs_a.keys() == {"visual", "proprio"} and obs_b.keys() == {VISUAL_LATENT, "proprio"}
        with torch.no_grad():
            want = enc.frozen_features(obs_a["visual"][None])[0]
        torch.testing.assert_close(obs_b[VISUAL_LATENT].float(), want, atol=2e-3, rtol=2e-3)
        for x, y in zip(a[1:3], b[1:3], strict=True):  # actions, states
            assert torch.equal(x, y)
        assert torch.equal(obs_a["proprio"], obs_b["proprio"])


@pytest.mark.parametrize("name", ["toy", "toy_shard"], ids=["shard_per_episode", "one_shard"])
def test_a_dataset_on_latents_serves_the_tokens_of_its_own_frames(collection, name):
    (plain, plain_trajs), (cached, trajs) = collection.load(), collection.load(latents=name)
    meta = trajs["valid"].latent_metas[0]
    assert meta["encoder"] == dino().cache_identity() and meta["split"] == "val"
    assert len(meta["shards"]) == (1 if name == "toy_shard" else len(trajs["valid"]))
    assert "source" not in meta  # no machine paths in a cache meant for the Hub
    for split in ("train", "valid"):
        assert_same_items(plain[split], cached[split])  # every window
        assert_same_items(plain_trajs[split], trajs[split])  # every whole episode


def test_a_subset_of_episodes_reads_its_rows_of_the_full_split_cache(collection):
    (plain, plain_trajs), (cached, trajs) = (
        collection.load(n_rollout=1),
        collection.load(n_rollout=1, latents="toy"),
    )
    assert len(trajs["train"]) == 1 < trajs["train"].readers[0].num_episodes
    assert_same_items(plain["train"], cached["train"])
    assert_same_items(plain_trajs["train"], trajs["train"])


def test_a_frame_outside_its_episode_is_refused(collection):
    reader = LeRobotV3Reader(collection.root / "train")
    reader.attach_frame_cache()
    reader.attach_latents("toy")
    # the frame cache holds every row of an episode, the latent cache its valid rows (a
    # two-room episode has one frame more than valid rows)
    for cache, n in (
        (reader.frame_cache, reader.episode_lengths[0]),
        (reader.latent_cache, reader.valid_counts[0]),
    ):
        cache.rows(0, [n - 1])  # the last row of episode 0 ...
        with pytest.raises(IndexError, match="outside an episode"):
            cache.rows(0, [n])  # ... and one past it, which is episode 1's first row
        with pytest.raises(IndexError, match="outside an episode"):
            cache.rows(1, [-1])


@pytest.mark.parametrize("make", [dino, projected], ids=["dino", "dino_channel"])
def test_the_encoder_maps_cached_tokens_to_what_it_computes_from_frames(collection, make):
    (plain, _), (cached, _) = collection.load(), collection.load(latents="toy")
    enc = VisualProprioEncoder(visual=make())
    batch = [plain["train"][i][0] for i in range(4)], [cached["train"][i][0] for i in range(4)]
    frames, latents = ({k: torch.stack([o[k] for o in b]) for k in b[0]} for b in batch)
    with torch.no_grad():
        torch.testing.assert_close(enc(latents), enc(frames), atol=5e-3, rtol=5e-3)


def test_a_backbone_without_a_cache_path_or_with_another_identity_is_refused(
    collection, monkeypatch
):
    reader = LeRobotV3Reader(collection.root / "train")
    fingerprint = reader.episode_fingerprint()
    meta = LatentCache.open(reader.root, "toy", reader.valid_counts, fingerprint).meta
    check_latent_meta(meta, encoder=projected(), transform=TRANSFORM)  # same backbone
    with pytest.raises(ValueError, match="encoder differs"):
        check_latent_meta(meta, encoder=dino("x_norm_clstoken"), transform=TRANSFORM)
    with pytest.raises(ValueError, match="transform differs"):
        check_latent_meta(meta, encoder=dino(), transform={**TRANSFORM, "img_size": 64})
    with pytest.raises(ValueError, match="no frozen backbone"):
        check_latent_meta(meta, encoder=nn.Linear(2, 2), transform=TRANSFORM)
    torch.manual_seed(1)  # the same backbone name under other weights
    other = FrameBackbone()
    with monkeypatch.context() as m:
        m.setattr(torch.hub, "load", lambda *args, **kwargs: other)
        retrained = dino()
    assert retrained.cache_identity()["weights_sha256"] != dino().cache_identity()["weights_sha256"]
    with pytest.raises(ValueError, match="encoder differs"):
        check_latent_meta(meta, encoder=retrained, transform=TRANSFORM)
    with pytest.raises(ValueError, match="no frozen backbone"):
        VisualProprioEncoder(visual=_Scratch())({VISUAL_LATENT: torch.zeros(1, 1, 4, WIDTH)})
    with pytest.raises(ValueError, match="other episodes"):
        LatentCache.open(reader.root, "toy", [1, 2], fingerprint)
    with pytest.raises(ValueError, match="other episodes"):  # same lengths, other episodes
        LatentCache.open(reader.root, "toy", reader.valid_counts, "0" * 64)


class _Scratch(Encoder):
    """A trainable encoder: its latents change as it trains, so none can be cached."""

    emb_dim = WIDTH
    num_tokens = 4

    def forward(self, x):
        raise AssertionError("not reached")


def test_a_run_on_latents_checks_the_cache_and_refuses_a_decoder(collection):
    _, trajs = collection.load(latents="toy")
    trainer: Any = SimpleNamespace(train_traj_dset=trajs["train"], val_traj_dset=trajs["valid"])
    cfg = OmegaConf.create({"dataset": {"transform": TRANSFORM}})
    encoder = VisualProprioEncoder(visual=projected())
    model: Any = SimpleNamespace(encoder=encoder, heads={})
    Trainer._check_latent_cache(trainer, cfg, model)
    with_decoder: Any = SimpleNamespace(encoder=encoder, heads={"decoder": None})
    with pytest.raises(ValueError, match="no frames for the decoder"):
        Trainer._check_latent_cache(trainer, cfg, with_decoder)
    with pytest.raises(ValueError, match="transform differs"):
        no_transform = OmegaConf.create({"dataset": {"transform": None}})
        Trainer._check_latent_cache(trainer, no_transform, model)
    # every split is checked: a validation cache built with another transform is refused
    val_meta = trajs["valid"].readers[0].latent_cache.meta
    trajs["valid"].readers[0].latent_cache.meta = {**val_meta, "transform": None}
    try:
        with pytest.raises(ValueError, match="transform differs"):
            Trainer._check_latent_cache(trainer, cfg, model)
    finally:
        trajs["valid"].readers[0].latent_cache.meta = val_meta


def test_a_latent_cache_is_built_from_whole_splits_only(collection, tmp_path):
    _, trajs = collection.loader(
        default_transform(IMG), n_rollout=1, data_path=str(collection.root), num_pred=1
    )
    dset = trajs["train"]
    with pytest.raises(ValueError, match="whole split"):
        write_latent_cache(dset, dset.readers[0], dino(), tmp_path / "toy", meta={}, device="cpu")


# -- a collection over several splits ---------------------------------------------------


@dataclass(frozen=True)
class Spec:
    state_dim: int = 3
    action_dim: int = 2
    proprio_dim: int = 2


def test_a_collection_over_two_splits_maps_each_item_to_its_split(tmp_path):
    """Items of a CollectionDataset over the splits ``a`` then ``b`` come from both
    splits' caches, each at its own episode numbering; a cache built for each split
    through the dataset holds that split's episodes in order."""
    g = torch.Generator().manual_seed(5)

    def episodes(lengths):
        for n in lengths:
            actions = torch.rand(n, 2, generator=g) - 0.5
            actions[-1] = 0  # the last real step carries no outgoing action
            yield Episode(
                states=torch.randn(n, 3, generator=g),
                actions=actions,
                rewards=torch.zeros(n),
                frames=torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g),
                proprio=torch.randn(n, 2, generator=g),
            )

    root = tmp_path / "toy"
    writer = CollectionWriter(Spec(), "toy", root)
    for split, lengths in (("a", [7, 9, 6]), ("b", [8, 7]), ("c", [9])):
        writer.add_split(split, episodes(lengths), {"path": split})
    writer.write("toy")

    def load(**kwargs):
        np.random.seed(0)  # noqa: NPY002 -- the slicer permutes its windows with the global RNG
        return load_collection_slice_train_val(
            Spec(),
            default_transform(IMG),
            "toy",
            str(root),
            train_splits=("a", "b"),
            val_splits=("c",),
            num_hist=2,
            num_pred=1,
            frameskip=2,
            **kwargs,
        )

    _, trajs = load()
    for dset in trajs.values():
        for reader in dset.readers:  # split b's episodes are items 3-4 of the train side
            write_latent_cache(
                dset,
                reader,
                dino(),
                cache_dir(reader.root, "toy"),
                meta={},
                device="cpu",
                num_workers=0,
                shard_bytes=1,
            )
    (plain, plain_trajs), (cached, trajs) = load(), load(latents="toy")
    assert [r.root.name for r in trajs["train"].readers] == ["a", "b"]
    for split in ("train", "valid"):
        assert_same_items(plain[split], cached[split])
        assert_same_items(plain_trajs[split], trajs[split])


# -- building ---------------------------------------------------------------------------


class _Failing(DinoV2Encoder):
    """A backbone that encodes the first ``ok`` frames' batches, then gives ``bad``."""

    def __init__(self, ok: int, bad: Any) -> None:
        super().__init__(name="toy", feature_key="x_norm_patchtokens", image_size=IMG)
        self.calls, self.ok, self.bad = 0, ok, bad

    def frozen_features(self, x):
        self.calls += 1
        z = super().frozen_features(x)
        if self.calls <= self.ok:
            return z
        if isinstance(self.bad, Exception):
            raise self.bad
        return z * self.bad  # nan or inf


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_non_finite_latents_fail_the_build(collection, tmp_path, bad):
    _, trajs = collection.load()
    dset = trajs["train"]
    with pytest.raises(ValueError, match="non-finite"):
        write_latent_cache(
            dset,
            dset.readers[0],
            _Failing(1, bad),
            tmp_path / "toy",
            meta={},
            device="cpu",
            num_workers=0,
        )
    assert list(tmp_path.iterdir()) == []  # no cache, no temporary directory, no lock


def test_a_failed_rebuild_keeps_the_old_cache_and_a_second_build_is_locked_out(collection):
    _, trajs = collection.load()
    dset = trajs["train"]
    out = cache_dir(dset.readers[0].root, "toy")
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(RuntimeError, match="boom"):
        write_latent_cache(
            dset,
            dset.readers[0],
            _Failing(1, RuntimeError("boom")),
            out,
            meta={},
            device="cpu",
            num_workers=0,
            overwrite=True,
        )
    assert sorted(p.name for p in out.iterdir()) == before  # the old cache, untouched
    assert sorted(p.name for p in out.parent.iterdir()) == ["toy", "toy_shard"]
    lock = out.with_name(".toy.lock")
    lock.touch()  # a build of this cache in progress
    try:
        with pytest.raises(FileExistsError, match="another build"):
            write_latent_cache(dset, dset.readers[0], dino(), out, meta={}, overwrite=True)
    finally:
        lock.unlink()


def test_caches_are_hidden_from_the_collection_and_refused_after_a_re_render(collection, tmp_path):
    from jepa_agent.hub import _listed_files

    listed = [p.as_posix() for p in _listed_files(collection.root)]
    assert listed and not [p for p in listed if "frames" in p or "latents" in p or ".tmp" in p]
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    LeRobotV3Reader(copy / "train").attach_frame_cache()  # a copy keeps its caches valid
    video = copy / "train" / LeRobotV3Reader(copy / "train").video_files()[0]
    with open(video, "ab") as f:  # re-rendered in place: same episodes, other video bytes
        f.write(b"\0")
    reader = LeRobotV3Reader(copy / "train")
    with pytest.raises(ValueError, match="other episodes"):
        reader.attach_frame_cache()
    with pytest.raises(ValueError, match="other episodes"):
        reader.attach_latents("toy")


def test_trainers_that_need_frames_refuse_cached_latents(collection):
    (_, frames), (_, latents) = collection.load(), collection.load(latents="toy")
    require_frames(frames.values(), "decoder probe")  # frames, or a frame cache, pass
    with pytest.raises(ValueError, match="decoder probe trains on frames"):
        require_frames(latents.values(), "decoder probe")

"""Camera views: the sibling-collection layout, normalization, and the loader's pairing."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
pytest.importorskip("pyarrow")
pytest.importorskip("imageio_ffmpeg")

from jepa_agent.data.collection import (  # noqa: E402
    CollectionDataset,
    CollectionWriter,
    Episode,
    _same_episodes,
    collection_view,
    load_collection_slice_train_val,
    view_path,
)
from jepa_agent.data.transforms import default_transform  # noqa: E402


@dataclass(frozen=True)
class Spec:
    state_dim: int = 3
    action_dim: int = 2
    proprio_dim: int = 1


def write(out: Path, value: int, lengths=(4, 5), view: str = "side", start: int = 0) -> None:
    writer = CollectionWriter(Spec(), "toy", out, view=view)
    episodes = [
        Episode(
            states=torch.arange(start, start + n * 3, dtype=torch.float32).view(n, 3),
            actions=torch.zeros(n, 2),
            rewards=torch.zeros(n),
            frames=torch.full((n, 32, 32, 3), value, dtype=torch.uint8),
        )
        for n in lengths
    ]
    writer.add_split("train", iter(episodes), {"path": "toy"})
    writer.write("toy")


def test_float64_states_stay_float64_and_pair_with_their_render(tmp_path):
    def write64(out: Path, view: str, value: int) -> None:
        writer = CollectionWriter(Spec(), "toy", out, view=view)
        episodes = [
            Episode(
                states=torch.arange(n * 3, dtype=torch.float64).view(n, 3) / 3 + 1e-12,
                actions=torch.zeros(n, 2),
                rewards=torch.zeros(n),
                frames=torch.full((n, 32, 32, 3), value, dtype=torch.uint8),
            )
            for n in (4, 5)
        ]
        writer.add_split("train", iter(episodes), {"path": "toy"})
        writer.write("toy")

    write64(tmp_path / "task" / "play", "side", 60)
    write64(tmp_path / "task" / "play-wrist", "wrist", 200)
    split = tmp_path / "task" / "play" / "train"
    from jepa_agent.data.lerobot import LeRobotV3Reader

    assert LeRobotV3Reader(split).column("observation.state").dtype == torch.float64
    both = CollectionDataset(Spec(), "toy", split, views=["side", "wrist"])  # exact pairing
    assert both.states.dtype == torch.float64 and both.states[0, 0, 0].item() == 1e-12


def test_discard_removes_what_an_unfinished_collection_staged(tmp_path):
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    frames = torch.zeros(4, 32, 32, 3, dtype=torch.uint8)
    episode = Episode(torch.ones(4, 3), torch.zeros(4, 2), torch.zeros(4), frames)
    writer.add_split("train", iter([episode]), {"path": "toy"})
    (tmp_path / ".play.converting").mkdir()  # a conversion that failed partway
    writer.discard()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".play.lock"]  # the lock stays


def test_a_writer_resolves_out_and_refuses_a_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    writer = CollectionWriter(Spec(), "toy", Path("a/.."))
    assert writer.final == tmp_path and writer.out == tmp_path.parent / f".{tmp_path.name}.raw"
    with pytest.raises(ValueError, match="filesystem root"):
        CollectionWriter(Spec(), "toy", Path("/"))


def test_view_path_names_the_sibling_collection():
    assert view_path(Path("/d/pullcube/transformed/train"), "wrist") == Path(
        "/d/pullcube/transformed-wrist/train"
    )


def test_default_transform_normalizes_any_channel_count():
    for channels in (3, 6):
        x = torch.rand(2, channels, 32, 32)
        assert torch.allclose(default_transform(32)(x), x * 2 - 1, atol=1e-6)


def test_two_views_stack_on_the_channel_axis_in_order(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, view="wrist")
    split = tmp_path / "task" / "play" / "train"
    one = CollectionDataset(Spec(), "toy", split)
    two = CollectionDataset(Spec(), "toy", split, views=["side", "wrist"])
    assert one.load_visual_frames(1, [0, 4]).shape == (2, 3, 32, 32)
    frames = two.load_visual_frames(1, [0, 4])
    assert frames.shape == (2, 6, 32, 32)
    assert abs(frames[:, :3].mean().item() - 60 / 255) < 0.02  # video coding is lossy
    assert abs(frames[:, 3:].mean().item() - 200 / 255) < 0.02
    assert torch.equal(two.states, one.states)


def test_a_sibling_with_other_episodes_is_refused(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, lengths=(4, 6), view="wrist")
    with pytest.raises(ValueError, match="episode by episode"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "wrist"]
        )


def test_a_partial_render_serves_the_episodes_it_holds(tmp_path):
    write(tmp_path / "task" / "play", value=60, lengths=(4, 5, 6))
    write(tmp_path / "task" / "play-wrist", value=200, lengths=(4, 5), view="wrist")
    split = tmp_path / "task" / "play" / "train"
    two = CollectionDataset(Spec(), "toy", split, n_rollout=2, views=["side", "wrist"])
    assert two.load_visual_frames(1, [0]).shape[0] == 1
    with pytest.raises(ValueError, match="episode by episode"):  # the third is not rendered
        CollectionDataset(Spec(), "toy", split, views=["side", "wrist"])


def test_a_split_none_of_whose_episodes_are_loaded_needs_no_sibling(tmp_path):
    write(tmp_path / "a", value=60)
    write(tmp_path / "a-wrist", value=200, view="wrist")
    write(tmp_path / "b", value=60)  # never rendered
    paths = [tmp_path / "a" / "train", tmp_path / "b" / "train"]
    CollectionDataset(Spec(), "toy", paths, n_rollout=2, views=["side", "wrist"])
    with pytest.raises(FileNotFoundError, match="no 'wrist' sibling"):
        CollectionDataset(Spec(), "toy", paths, views=["side", "wrist"])


def test_a_sibling_of_the_same_lengths_with_other_states_is_refused(tmp_path):
    # another shard of the same episode lengths copied to the sibling's place
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, view="wrist", start=100)
    with pytest.raises(ValueError, match="episode by episode"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "wrist"]
        )


def test_padded_rows_of_the_source_do_not_break_the_pairing():
    """A render copies the valid rows only, so rows past an episode's valid count, which
    a padded source holds and its render does not, are not compared."""

    def reader(states: Any, valid_counts: list[int]) -> Any:
        return SimpleNamespace(
            column=lambda name: states, valid_counts=valid_counts, num_episodes=len(valid_counts)
        )

    source = torch.arange(2 * 5 * 3, dtype=torch.float32).view(2, 5, 3)
    render = source.clone()
    render[0, 4] = 0  # the source's padded row 4 of episode 0
    assert _same_episodes(reader(source, [4, 5]), reader(render, [4, 5]), 2)
    render[1, 4] = 0  # a valid row
    assert not _same_episodes(reader(source, [4, 5]), reader(render, [4, 5]), 2)
    assert _same_episodes(reader(source, [4, 5]), reader(render, [4, 5]), 1)  # a prefix


def test_a_sibling_that_records_another_view_is_refused(tmp_path):
    # a side render written to the wrist sibling's place
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, view="side")
    with pytest.raises(ValueError, match="records the 'side' view, not 'wrist'"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "wrist"]
        )


def test_views_are_distinct(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    with pytest.raises(ValueError, match="distinct"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "side"]
        )


def test_every_view_is_read_from_the_collection_that_records_it(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, view="wrist")
    split = tmp_path / "task" / "play" / "train"
    # the sibling alone, and the views in the other order: the channels follow views
    wrist = CollectionDataset(Spec(), "toy", split, views=["wrist"]).load_visual_frames(1, [0])
    assert wrist.shape == (1, 3, 32, 32)
    assert abs(wrist.mean().item() - 200 / 255) < 0.02
    both = CollectionDataset(Spec(), "toy", split, views=["wrist", "side"])
    frames = both.load_visual_frames(1, [0])
    assert abs(frames[:, :3].mean().item() - 200 / 255) < 0.02
    assert abs(frames[:, 3:].mean().item() - 60 / 255) < 0.02
    # the sibling knows the view it records, so it needs no sibling of its own
    own = CollectionDataset(
        Spec(), "toy", tmp_path / "task" / "play-wrist" / "train", views=["wrist"]
    )
    assert abs(own.load_visual_frames(1, [0]).mean().item() - 200 / 255) < 0.02


def test_a_view_the_collection_does_not_record_needs_its_sibling(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    with pytest.raises(FileNotFoundError, match="records the 'side' view and has no 'top'"):
        CollectionDataset(Spec(), "toy", tmp_path / "task" / "play" / "train", views=["top"])


# -- the writer's output -------------------------------------------------------------


def episodes(n: int = 2, dtype=torch.float32) -> list:
    return [
        Episode(
            states=torch.arange(1, 13, dtype=dtype).view(4, 3) + e,
            actions=torch.zeros(4, 2),
            rewards=torch.zeros(4),
            frames=torch.full((4, 32, 32, 3), 60, dtype=torch.uint8),
        )
        for e in range(n)
    ]


def test_a_writer_refuses_an_existing_collection_unless_overwriting(tmp_path):
    write(tmp_path / "play", value=60)
    with pytest.raises(FileExistsError, match="pass overwrite"):
        CollectionWriter(Spec(), "toy", tmp_path / "play")
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play", overwrite=True)
    writer.add_split("train", iter(episodes(3)), {"path": "toy"})
    writer.write("toy")
    assert (
        CollectionDataset(Spec(), "toy", tmp_path / "play" / "train").seq_lengths.tolist()
        == [4] * 3
    )


def test_a_writer_refuses_outputs_that_overlap_its_inputs(tmp_path):
    (tmp_path / "raw").mkdir()
    for out in (tmp_path / "raw", tmp_path / "raw" / "out", tmp_path):
        with pytest.raises(ValueError, match="made from"):
            CollectionWriter(Spec(), "toy", out, inputs=[tmp_path / "raw"])
    with pytest.raises(ValueError, match="symbolic link"):
        (tmp_path / "link").symlink_to(tmp_path / "raw")
        CollectionWriter(Spec(), "toy", tmp_path / "link")


def test_a_writer_dropped_unfinished_lets_go_of_its_output(tmp_path):
    import gc

    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    del writer
    gc.collect()
    CollectionWriter(Spec(), "toy", tmp_path / "play").discard()


def test_a_second_writer_of_one_output_is_refused_until_the_first_is_done(tmp_path):
    first = CollectionWriter(Spec(), "toy", tmp_path / "play")
    with pytest.raises(FileExistsError, match="another writer"):
        CollectionWriter(Spec(), "toy", tmp_path / "play")
    first.discard()
    CollectionWriter(Spec(), "toy", tmp_path / "play").discard()


def test_a_writer_puts_back_a_collection_a_killed_swap_moved_aside(tmp_path):
    write(tmp_path / "play", value=60)
    aside = tmp_path / ".play.old-killed"
    aside.mkdir()
    (tmp_path / "play").rename(aside / "play")
    with pytest.raises(FileExistsError, match="pass overwrite"):  # it is back in place
        CollectionWriter(Spec(), "toy", tmp_path / "play")
    assert (tmp_path / "play" / "train").is_dir() and not aside.exists()


def test_reports_are_written_with_the_collection_and_listed_in_its_manifest(tmp_path):
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    writer.add_split("train", iter(episodes()), {"path": "toy"})
    writer.write("toy", extras={"summary.json": "{}"})
    outputs = json.loads((tmp_path / "play" / "manifest.json").read_text())["outputs"]
    assert (tmp_path / "play" / "summary.json").read_text() == "{}" and "summary.json" in outputs


@pytest.mark.parametrize("split", ["", ".", "..", "../out", "/abs", "a/b", ".hidden"])
def test_a_split_name_is_one_folder_name(tmp_path, split):
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    with pytest.raises(ValueError, match="one folder name"):
        writer.add_split(split, iter(episodes()), {"path": "toy"})
    writer.discard()


def test_a_writer_refuses_float64_states_after_float32_ones(tmp_path):
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    mixed = [*episodes(1), *episodes(1, torch.float64)]
    with pytest.raises(ValueError, match="float64 states after"):
        writer.add_split("train", iter(mixed), {"path": "toy"})
    writer.discard()


def test_the_camera_a_collection_records_falls_back_to_its_sources_then_side():
    def reader(manifest: dict) -> Any:
        return SimpleNamespace(sidecar={"source_manifest": manifest})

    assert collection_view(reader({"view": "wrist"})) == "wrist"
    assert collection_view(reader({"sources": [{"view": "wrist"}, {"view": "wrist"}]})) == "wrist"
    assert collection_view(reader({"sources": [{"path": "x"}]})) == "side"  # older collections
    assert collection_view(reader({})) == "side"


def test_stats_splits_normalize_from_the_named_splits_only(tmp_path):
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    writer.add_split("train", iter(episodes(2)), {"path": "toy"})
    writer.add_split("val", iter(episodes(2, torch.float32)[:1]), {"path": "toy"})
    writer.write("toy")
    _, train = load_collection_slice_train_val(
        Spec(), None, "toy", str(tmp_path / "play"), stats_splits=["train"]
    )
    _, val_only = load_collection_slice_train_val(
        Spec(), None, "toy", str(tmp_path / "play"), stats_splits=["val"]
    )
    alone = CollectionDataset(Spec(), "toy", tmp_path / "play" / "train")
    expected = alone.valid_rows(alone.states)
    val, val_val_only = train["valid"], val_only["valid"]
    assert isinstance(val, CollectionDataset) and isinstance(val_val_only, CollectionDataset)
    torch.testing.assert_close(val.state_mean, expected.mean(0))
    assert not torch.allclose(val_val_only.state_mean, val.state_mean)

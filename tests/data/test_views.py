"""Camera views: the sibling-collection layout, normalization, and the loader's pairing."""

from dataclasses import dataclass
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.collection import (  # noqa: E402
    CollectionDataset,
    CollectionWriter,
    Episode,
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


def test_a_sibling_of_the_same_lengths_with_other_states_is_refused(tmp_path):
    # another shard of the same episode lengths copied to the sibling's place
    write(tmp_path / "task" / "play", value=60)
    write(tmp_path / "task" / "play-wrist", value=200, view="wrist", start=100)
    with pytest.raises(ValueError, match="episode by episode"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "wrist"]
        )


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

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


def write(out: Path, value: int, lengths=(4, 5)) -> None:
    writer = CollectionWriter(Spec(), "toy", out)
    episodes = [
        Episode(
            states=torch.arange(n * 3, dtype=torch.float32).view(n, 3),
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
    write(tmp_path / "task" / "play-wrist", value=200)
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
    write(tmp_path / "task" / "play-wrist", value=200, lengths=(4, 6))
    with pytest.raises(ValueError, match="episode by episode"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "wrist"]
        )


def test_views_are_distinct(tmp_path):
    write(tmp_path / "task" / "play", value=60)
    with pytest.raises(ValueError, match="distinct"):
        CollectionDataset(
            Spec(), "toy", tmp_path / "task" / "play" / "train", views=["side", "side"]
        )

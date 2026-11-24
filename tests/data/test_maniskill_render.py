"""Rendering a camera view of a ManiSkill collection by replaying its states."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.collection import CollectionDataset, staging_path  # noqa: E402
from jepa_agent.data.envs.maniskill.collect import (  # noqa: E402
    CollectionConfig,
    Collector,
    Split,
    collect,
)
from jepa_agent.data.envs.maniskill.render import render  # noqa: E402
from jepa_agent.data.lerobot import LeRobotV3Reader  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

TASK = "maniskill_pushcube"


def test_rerendering_the_side_view_needs_a_new_collection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pass out"):
        render(tmp_path, TASK, view="side")
    with pytest.raises(ValueError, match="view must be"):
        render(tmp_path, TASK, view="top")


def test_the_output_is_never_the_source_or_an_unasked_replacement(tmp_path: Path) -> None:
    collection = tmp_path / "policy"
    collection.mkdir()
    for out in (collection, collection / "wrist", tmp_path):  # is, inside, contains
        with pytest.raises(ValueError, match="source collection"):
            render(collection, TASK, out=out, overwrite=True)
    # the writer's staging folder for out is the source
    staged = tmp_path / ".policy-copy.raw"
    staged.mkdir()
    with pytest.raises(ValueError, match="source collection"):
        render(staged, TASK, out=tmp_path / "policy-copy", overwrite=True)
    # ... and the converter's temp folder for out holds the source
    converting = tmp_path / ".policy-copy.converting" / "policy"
    converting.mkdir(parents=True)
    with pytest.raises(ValueError, match="source collection"):
        render(converting, TASK, out=tmp_path / "policy-copy", overwrite=True)
    (tmp_path / "policy-wrist").mkdir()  # the default output exists: an earlier render
    with pytest.raises(FileExistsError, match="--overwrite"):
        render(collection, TASK)


def test_out_is_normalized_and_never_a_root(tmp_path: Path, monkeypatch) -> None:
    from test_views import write

    write(tmp_path / "policy", value=60)
    monkeypatch.chdir(tmp_path / "policy")
    # "." is the source itself, though its name is empty
    with pytest.raises(ValueError, match="source collection"):
        render(Path("."), TASK, out=Path("."), overwrite=True)
    with pytest.raises(ValueError, match="filesystem root"):
        render(tmp_path / "policy", TASK, out=Path("/"), overwrite=True)
    with pytest.raises(ValueError, match="at least 1"):
        render(tmp_path / "policy", TASK, max_episodes=0)


def test_a_split_linked_in_from_the_output_is_refused(tmp_path: Path) -> None:
    from test_views import write

    write(tmp_path / "elsewhere", value=60)
    staged = tmp_path / ".policy-wrist.raw"
    (tmp_path / "elsewhere" / "train").rename(staged)
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "train").symlink_to(staged)
    with pytest.raises(ValueError, match="links into"):
        render(tmp_path / "policy", TASK)


def test_a_split_the_source_does_not_have_is_refused(tmp_path: Path) -> None:
    from test_views import write

    write(tmp_path / "policy", value=60)  # one split, train
    with pytest.raises(ValueError, match=r"has no split \['vall'\]"):
        render(tmp_path / "policy", TASK, splits=["train", "vall"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="has no split to render"):
        render(empty, TASK)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    from test_maniskill_collect import stub_official_policy

    root = tmp_path_factory.mktemp("render")
    with pytest.MonkeyPatch.context() as monkeypatch:
        stub_official_policy(monkeypatch, bias=0.3, logstd=-1.0)
        collect(
            CollectionConfig(
                output=root / TASK / "policy",
                task=TASK,
                collector=Collector.POLICY,
                splits=(Split("train", 3_000_600, 2), Split("val", 3_000_700, 1)),
                steps=6,
                image_size=64,
            )
        )
    return root / TASK / "policy"


@pytest.mark.gpu
@pytest.mark.env
def test_wrist_view_is_a_sibling_collection_the_loader_stacks(recorded: Path) -> None:
    report = render(recorded, TASK, image_size=64)
    assert {name: s["episodes"] for name, s in report["splits"].items()} == {"train": 2, "val": 1}
    assert report["splits"]["train"]["max_check_mae"] < 0.5
    assert (recorded.parent / "policy-wrist" / "render.json").is_file()
    wrist = LeRobotV3Reader(recorded.parent / "policy-wrist" / "train")
    assert wrist.fps == LeRobotV3Reader(recorded / "train").fps
    side = CollectionDataset(TASKS[TASK], TASK, recorded / "train")
    both = CollectionDataset(TASKS[TASK], TASK, recorded / "train", views=["side", "wrist"])
    torch.testing.assert_close(both.states, side.states, rtol=0, atol=0)
    frames = both.load_visual_frames(1, [0, 6])
    assert frames.shape == (2, 6, 64, 64)
    assert (frames[:, :3] - frames[:, 3:]).abs().mean() > 0.05  # two different cameras


@pytest.mark.gpu
@pytest.mark.env
def test_the_side_check_catches_the_wrong_marker_setting(recorded: Path, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="check --hide-goal"):
        render(recorded, TASK, hide_goal=True, image_size=64, out=tmp_path / "wrist")
    assert not staging_path(tmp_path / "wrist").exists()  # a failed render leaves no frames
    # re-rendering the recorded view without its marker: the same episodes, other pixels
    render(recorded, TASK, view="side", out_hide_goal=True, image_size=64, out=tmp_path / "bare")
    shown = CollectionDataset(TASKS[TASK], TASK, recorded / "train")
    bare = CollectionDataset(TASKS[TASK], TASK, tmp_path / "bare" / "train")
    torch.testing.assert_close(bare.states, shown.states, rtol=0, atol=0)
    assert (bare.load_visual_frames(0, [0]) - shown.load_visual_frames(0, [0])).abs().max() > 0.2


@pytest.mark.gpu
@pytest.mark.env
def test_a_wrist_collection_is_checked_against_its_own_view(recorded: Path, tmp_path: Path) -> None:
    wrist = tmp_path / "policy-wrist"
    render(recorded, TASK, image_size=64, out=wrist)
    # rendering the side view from the wrist collection re-renders the wrist view to check
    report = render(wrist, TASK, view="side", image_size=64, out=tmp_path / "side")
    assert report["splits"]["train"]["max_check_mae"] < 0.5
    side = CollectionDataset(TASKS[TASK], TASK, tmp_path / "side" / "train")
    shown = CollectionDataset(TASKS[TASK], TASK, recorded / "train")
    assert (side.load_visual_frames(0, [0]) - shown.load_visual_frames(0, [0])).abs().max() < 0.1

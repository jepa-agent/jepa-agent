"""Rendering a camera view of a ManiSkill collection by replaying its states."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.collection import (  # noqa: E402
    CollectionDataset,
    CollectionWriter,
    Episode,
    staging_path,
)
from jepa_agent.data.envs.maniskill.collect import (  # noqa: E402
    CollectionConfig,
    Collector,
    Split,
    collect,
)
from jepa_agent.data.envs.maniskill.render import (  # noqa: E402
    _files_under,
    recording,
    render,
    splits_of,
)
from jepa_agent.data.lerobot import LeRobotV3Reader  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

TASK = "maniskill_pushcube"


def made(out: Path, *, task: str = TASK, splits=("train",), image_size: int = 32) -> Path:
    """A small collection recorded as ``task``, without the simulator."""
    spec = TASKS[task]
    writer = CollectionWriter(spec, task, out)
    for split in splits:
        episode = Episode(
            states=torch.rand(4, spec.state_dim) + 0.1,
            actions=torch.cat([torch.rand(3, spec.action_dim), torch.zeros(1, spec.action_dim)]),
            rewards=torch.zeros(4),
            frames=torch.zeros(4, image_size, image_size, 3, dtype=torch.uint8),
        )
        writer.add_split(split, iter([episode]), {"path": "test", "hide_goal": True})
    writer.write(task)
    return out


def test_rerendering_the_side_view_needs_a_new_collection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pass out"):
        render(tmp_path, TASK, view="side")
    with pytest.raises(ValueError, match="view must be"):
        render(tmp_path, TASK, view="top")


def test_the_output_is_never_the_source_or_an_unasked_replacement(tmp_path: Path) -> None:
    collection = made(tmp_path / "policy")
    # is, inside, contains the source; its staging or converting folder is or holds it
    for out in (collection, collection / "wrist", tmp_path):
        with pytest.raises(ValueError, match="made from"):
            render(collection, out=out, overwrite=True)
    for source, out in (
        (tmp_path / ".copy.raw", tmp_path / "copy"),
        (tmp_path / ".copy2.converting" / "policy", tmp_path / "copy2"),
    ):
        made(source)
        with pytest.raises(ValueError, match="made from"):
            render(source, out=out, overwrite=True)
    made(tmp_path / "policy-wrist")  # the default output exists: an earlier render
    with pytest.raises(FileExistsError, match="pass overwrite"):
        render(collection)


def test_out_and_the_source_are_normalized_and_never_a_root(tmp_path: Path, monkeypatch) -> None:
    collection = made(tmp_path / "policy")
    monkeypatch.chdir(collection)
    with pytest.raises(ValueError, match="made from"):  # "." is the source, though nameless
        render(Path("."), out=Path("."), overwrite=True)
    with pytest.raises(ValueError, match="filesystem root"):
        render(collection, out=Path("/"), overwrite=True)
    with pytest.raises(ValueError, match="at least 1"):
        render(collection, max_episodes=0)
    with pytest.raises(ValueError, match="single split"):
        render(collection / "train")


def test_the_recordings_settings_are_the_defaults_and_a_contradiction_is_refused(
    tmp_path: Path,
) -> None:
    collection = made(tmp_path / "policy")
    with pytest.raises(ValueError, match="recorded with 'maniskill_pushcube'"):
        render(collection, "maniskill_pullcube")
    with pytest.raises(ValueError, match="recorded with 32"):
        render(collection, image_size=224)
    with pytest.raises(ValueError, match="recorded with True"):
        render(collection, hide_goal=False)
    reader = LeRobotV3Reader(collection / "train")
    assert recording(reader) == {"task": TASK, "image_size": 32, "hide_goal": True}


def test_each_split_reads_its_own_recorded_setting(tmp_path: Path) -> None:
    spec = TASKS[TASK]
    writer = CollectionWriter(spec, TASK, tmp_path / "mixed")
    for split, hide in (("shown", False), ("hidden", True)):
        episode = Episode(
            states=torch.rand(4, spec.state_dim) + 0.1,
            actions=torch.cat([torch.rand(3, spec.action_dim), torch.zeros(1, spec.action_dim)]),
            rewards=torch.zeros(4),
            frames=torch.zeros(4, 32, 32, 3, dtype=torch.uint8),
        )
        writer.add_split(split, iter([episode]), {"path": "test", "hide_goal": hide})
    writer.write(TASK)
    hidden = LeRobotV3Reader(tmp_path / "mixed" / "hidden")
    assert recording(hidden)["hide_goal"] is True
    with pytest.raises(ValueError, match="recorded with True"):
        render(tmp_path / "mixed", splits=["hidden"], hide_goal=False)


def test_splits_keep_the_collections_order(tmp_path: Path) -> None:
    collection = made(tmp_path / "policy", splits=("val", "train"))
    assert [d.name for d in splits_of(collection)] == ["val", "train"]
    with pytest.raises(ValueError, match=r"has no split \['vall'\]"):
        render(collection, splits=["train", "vall"])


def test_collect_checks_the_folder_it_will_replace(tmp_path: Path) -> None:
    made(tmp_path / "done")  # "done/missing/.." is "done", which holds a collection
    config = CollectionConfig(
        output=tmp_path / "done" / "missing" / "..",
        task=TASK,
        collector=Collector.POLICY,
        splits=(Split("train", 3_000_600, 1),),
    )
    with pytest.raises(FileExistsError, match="pass overwrite"):
        collect(config)


def test_a_split_linked_in_from_the_output_is_refused(tmp_path: Path) -> None:
    staged = made(tmp_path / ".policy-wrist.raw")
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "train").symlink_to(staged / "train")
    with pytest.raises(ValueError, match="made from"):
        render(tmp_path / "policy")
    # also when that split is not among those rendered
    made(tmp_path / "other")
    (tmp_path / "policy" / "val").symlink_to(tmp_path / "other" / "train")
    out = made(tmp_path / "out")
    (tmp_path / "policy" / "train").unlink()
    (tmp_path / "policy" / "train").symlink_to(out / "train")
    with pytest.raises(ValueError, match="made from"):
        render(tmp_path / "policy", splits=["val"], out=out, overwrite=True)


def test_a_file_linked_into_a_split_from_the_output_is_refused(tmp_path: Path) -> None:
    collection = made(tmp_path / "policy")
    out = made(tmp_path / "out")
    info = collection / "train" / "meta" / "info.json"
    (out / "kept.json").write_text(info.read_text())
    info.unlink()
    info.symlink_to(out / "kept.json")  # the split is outside out, one of its files is in it
    with pytest.raises(ValueError, match="made from"):
        render(collection, out=out, overwrite=True)


def test_a_file_linked_from_the_output_below_a_linked_folder_is_refused(tmp_path: Path) -> None:
    collection = made(tmp_path / "policy")
    out = made(tmp_path / "out")
    meta = collection / "train" / "meta"
    meta.rename(tmp_path / "shared")  # the split's meta folder is a link to a folder
    meta.symlink_to(tmp_path / "shared", target_is_directory=True)
    info = tmp_path / "shared" / "info.json"
    (out / "kept.json").write_text(info.read_text())
    info.unlink()
    info.symlink_to(out / "kept.json")  # whose file is a link into the output
    with pytest.raises(ValueError, match="made from"):
        render(collection, out=out, overwrite=True)
    # a link back up the tree ends the walk
    (tmp_path / "shared" / "loop").symlink_to(collection / "train", target_is_directory=True)
    assert (out / "kept.json").resolve() in set(_files_under(collection / "train"))


def test_the_command_line_maps_onto_render(monkeypatch) -> None:
    from jepa_agent.data.envs.maniskill import render as module

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        module,
        "render",
        lambda *a, **kw: seen.update(args=a, kw=kw) or {"splits": {}, "seconds": 0},
    )
    module.main(["--collection-dir", "c", "--no-hide-goal", "--out-hide-goal", "--splits", "val"])
    assert seen["args"] == (Path("c"), None)
    assert seen["kw"]["hide_goal"] is False and seen["kw"]["out_hide_goal"] is True
    assert seen["kw"]["image_size"] is None and seen["kw"]["splits"] == ["val"]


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
    with pytest.raises(ValueError, match="recorded with False"):  # the recording says so
        render(recorded, TASK, hide_goal=True, image_size=64, out=tmp_path / "wrist")
    # a collection written before the setting was recorded: the pixel check catches it
    older = tmp_path / "older"
    shutil.copytree(recorded, older)
    for sidecar in older.glob("*/meta/jepa_agent.json"):
        meta = json.loads(sidecar.read_text())
        for source in meta["source_manifest"]["sources"]:
            source.pop("hide_goal", None)
        sidecar.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="check --hide-goal"):
        render(older, TASK, hide_goal=True, image_size=64, out=tmp_path / "wrist")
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

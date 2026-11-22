"""The ManiSkill pilot's task configs: every collection (after sharding) is a valid
collector configuration, scene seeds never overlap, and the manifests name one collect
line per collection and one wrist render per collection that asks for it."""

import importlib.util
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")  # the driver imports the collector

PROJECT = Path(__file__).parents[3] / "projects" / "maniskill-pilot"
_spec = importlib.util.spec_from_file_location("maniskill_pilot_driver", PROJECT / "pilot.py")
assert _spec is not None and _spec.loader is not None
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)

TASKS = sorted(p.stem for p in (PROJECT / "configs" / "tasks").glob("*.yaml"))


def test_the_four_cube_tasks_share_one_controller() -> None:
    from jepa_agent.envs.maniskill.state import TASKS as REGISTRY

    assert TASKS == ["pickcube", "pokecube", "pullcube", "pushcube"]
    envs = [REGISTRY[str(pilot.task_config(task).env)] for task in TASKS]
    assert {(spec.control_mode, spec.action_dim) for spec in envs} == {("pd_ee_delta_pose", 7)}


@pytest.mark.parametrize("task", TASKS)
def test_task_collections_are_valid_and_seed_ranges_disjoint(task: str, tmp_path: Path) -> None:
    cfg = pilot.task_config(task)
    assert set(cfg.collections) == {*(f"officialtf-{k}" for k in range(6)), "officialtf-val"}
    ranges: dict[str, list[range]] = {}
    for name in cfg.collections:
        config = pilot.collection_config(cfg, name, root=tmp_path)
        assert config.output == tmp_path / name and config.task == cfg.env
        assert config.hide_goal and not config.deterministic
        start = 0
        for split in config.splits:
            scenes = config.attempts if config.success_only else split.episodes
            start = start if split.seed_start is None else split.seed_start
            purpose = split.name
            ranges.setdefault(purpose, []).append(range(start, start + scenes))  # an upper bound
            start += scenes
    spans = [(r.start, r.stop, purpose) for purpose, rs in ranges.items() for r in rs]
    for start, stop, purpose in spans:
        for other_start, other_stop, other in spans:
            if (start, purpose) != (other_start, other):
                assert stop <= other_start or other_stop <= start, (purpose, other)
    assert sum(len(r) for r in ranges["train"]) == 4032
    assert sum(len(r) for r in ranges["val"]) == 360


def test_shards_split_the_training_episodes_and_keep_the_rest() -> None:
    from omegaconf import OmegaConf

    collections = OmegaConf.create(
        {"c": {"collector": "policy", "shards": 3, "splits": {"train": [10, 7], "val": [50, 2]}}}
    )
    expanded = pilot.expand_shards(collections)
    assert {name: next(iter(spec.splits.values())) for name, spec in expanded.items()} == {
        "c-0": [10, 3],
        "c-1": [13, 3],
        "c-2": [16, 1],
        "c-val": [50, 2],
    }
    with pytest.raises(ValueError, match="exceed one shard"):
        pilot.expand_shards(
            OmegaConf.create({"c": {"shards": 3, "splits": {"train": [0, 3], "val": [9, 4]}}})
        )


def test_unknown_collection_keys_are_refused(tmp_path: Path) -> None:
    cfg = pilot.task_config("pushcube")
    cfg.collections["officialtf-val"].noise = 0.5
    with pytest.raises(ValueError, match="unknown collection keys"):
        pilot.collection_config(cfg, "officialtf-val", root=tmp_path)


def test_manifests_collect_every_collection_and_render_the_wrist_views(
    tmp_path: Path, monkeypatch
) -> None:
    out = tmp_path / "manifests"
    argv = ["pilot.py", "manifests", "--root", str(tmp_path / "data")]
    argv += ["--tasks", "pushcube", "pickcube", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    pilot.main()
    collect = (out / "collect.txt").read_text().splitlines()
    render = (out / "render.txt").read_text().splitlines()
    assert len(collect) == len(render) == 2 * 7
    assert collect[0].endswith(
        f"collect --root {tmp_path}/data --task pushcube --collection officialtf-0"
    )
    assert render[-1].endswith(
        f"--collection-dir {tmp_path}/data/pickcube/officialtf-val "
        "--task maniskill_pickcube_pose --hide-goal"
    )


def test_manifest_lines_quote_paths_with_spaces(tmp_path: Path, monkeypatch) -> None:
    root, out = tmp_path / "my data", tmp_path / "manifests"
    argv = ["pilot.py", "manifests", "--root", str(root), "--tasks", "pushcube"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    pilot.main()
    collect = shlex.split((out / "collect.txt").read_text().splitlines()[0])
    render = shlex.split((out / "render.txt").read_text().splitlines()[0])
    assert collect[collect.index("--root") + 1] == str(root)
    assert render[render.index("--collection-dir") + 1] == str(root / "pushcube" / "officialtf-0")


def test_collect_skips_finished_shards_and_restarts_interrupted_ones(
    tmp_path: Path, monkeypatch
) -> None:
    configs: list[Any] = []
    monkeypatch.setattr(pilot, "collect", configs.append)
    argv = ["pilot.py", "collect", "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--task", "pokecube", "--collection", "officialtf-2"])
    shard = tmp_path / "pokecube" / "officialtf-2"
    shard.mkdir(parents=True)  # an interrupted run
    pilot.main()
    assert [c.output for c in configs] == [shard] and not shard.exists()
    assert len(list(shard.parent.glob("officialtf-2.interrupted-*"))) == 1
    assert configs[0].splits == (pilot.Split("train", 8_001_344, 672),)
    shard.mkdir()
    (shard / "summary.json").write_text("{}")
    pilot.main()
    assert len(configs) == 1

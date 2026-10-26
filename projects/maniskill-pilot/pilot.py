"""ManiSkill data pilot: collect each task's collections from ManiSkill3's PPO policies.

Tasks (``configs/tasks/<task>.yaml``) define the collections and their splits. Every
task lives under ``<root>/<task>``, one collection per folder, one split per
subfolder. A collection with ``shards: N`` is collected as one collection per N
training episodes (``<name>-0``, ``<name>-1``, ...) plus one per other split
(``<name>-val``), since one process can build only about 1,100 ManiSkill scenes before
Vulkan refuses another. This entry point never submits jobs.

- ``collect``: one collection (or shard) of a task, all its splits in one run.
- ``manifests``: one command per line for job arrays: the collections, then the wrist
  view of every collection that has ``wrist: true``.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from jepa_agent.data.envs.maniskill.collect import CollectionConfig, Collector, Split, collect

PROJECT = Path(__file__).resolve().parent
CONFIGS = PROJECT / "configs"
#: Collection keys that are collector options, passed through to CollectionConfig.
OPTIONS = ("success_only", "attempts", "hide_goal", "steps")


def _load_mapping(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"{path} must hold a mapping, not a list")
    return cfg


def expand_shards(collections: DictConfig) -> DictConfig:
    """A collection with ``shards: N`` becomes one collection per N training episodes,
    ``<name>-<k>``, plus ``<name>-<split>`` for each other split (at most N episodes)."""
    out: dict[str, Any] = {}
    for key, spec in collections.items():
        name = str(key)
        if "shards" not in spec:
            out[name] = spec
            continue
        size = int(spec.shards)
        base = {str(k): v for k, v in spec.items() if k not in ("shards", "splits")}
        for split_key, (start, episodes) in spec.splits.items():
            split = str(split_key)
            if split == "train":
                for k, first in enumerate(range(0, int(episodes), size)):
                    n = min(size, int(episodes) - first)
                    out[f"{name}-{k}"] = {**base, "splits": {split: [int(start) + first, n]}}
            elif int(episodes) <= size:
                out[f"{name}-{split}"] = {**base, "splits": {split: [start, episodes]}}
            else:
                raise ValueError(f"{name}/{split}: {episodes} episodes exceed one shard of {size}")
    return OmegaConf.create(out)


def task_config(task: str) -> DictConfig:
    cfg = _load_mapping(CONFIGS / "tasks" / f"{task}.yaml")
    cfg.collections = expand_shards(cfg.collections)
    return cfg


def collection_config(
    task: DictConfig, name: str, *, root: Path, ppo_root: Path
) -> CollectionConfig:
    spec = task.collections[name]
    unknown = set(spec) - {"collector", "stages", "splits", "wrist", *OPTIONS}
    if unknown:
        raise ValueError(f"{name}: unknown collection keys {sorted(unknown)}")
    return CollectionConfig(
        output=root / name,
        task=str(task.env),
        collector=Collector(spec.collector),
        splits=tuple(
            Split(str(k), None if v[0] is None else int(v[0]), int(v[1]))
            for k, v in spec.splits.items()
        ),
        stages=tuple(spec.stages),
        ppo_dir=ppo_root / str(task.ppo_run),
        **{key: spec[key] for key in OPTIONS if key in spec},
    )


def collect_command(args: argparse.Namespace) -> None:
    root = args.root / args.task
    config = collection_config(
        task_config(args.task), args.collection, root=root, ppo_root=args.ppo_root
    )
    if (config.output / "summary.json").exists():
        print(f"{config.output} already complete", flush=True)
        return
    if config.output.exists():  # a preempted run: keep it aside and redo the collection whole
        config.output.rename(
            config.output.with_name(f"{config.output.name}.interrupted-{time.time_ns()}")
        )
    collect(config)


def manifests_command(args: argparse.Namespace) -> None:
    python, me = sys.executable, Path(__file__).resolve()
    paths = f"--root {args.root} --ppo-root {args.ppo_root}"
    collect_lines, render_lines = [], []
    for task in args.tasks:
        cfg = task_config(task)
        for name, spec in cfg.collections.items():
            collect_lines.append(f"{python} {me} collect {paths} --task {task} --collection {name}")
            if spec.get("wrist", False):
                hide = " --hide-goal" if spec.get("hide_goal", False) else ""
                render_lines.append(
                    f"{python} -m jepa_agent.data.envs.maniskill.render "
                    f"--collection-dir {args.root / task / str(name)} --task {cfg.env}{hide}"
                )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, lines in (("collect", collect_lines), ("render", render_lines)):
        path = args.out / f"{name}.txt"
        path.write_text("".join(line + "\n" for line in lines))
        print(f"{name}: {len(lines)} commands -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, required=True, help="Collections: <root>/<task>")
    common.add_argument(
        "--ppo-root", type=Path, required=True, help="Policies: <ppo_root>/<ppo_run>"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect", parents=[common])
    collect_parser.add_argument("--task", required=True)
    collect_parser.add_argument("--collection", required=True)
    manifests_parser = commands.add_parser("manifests", parents=[common])
    manifests_parser.add_argument("--tasks", nargs="+", required=True)
    manifests_parser.add_argument("--out", type=Path, required=True, help="Manifest folder")
    args = parser.parse_args()
    args.root, args.ppo_root = args.root.resolve(), args.ppo_root.resolve()
    {"collect": collect_command, "manifests": manifests_command}[args.command](args)


if __name__ == "__main__":
    main()

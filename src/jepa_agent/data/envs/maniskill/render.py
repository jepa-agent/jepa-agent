"""Render a camera view for an existing ManiSkill collection from its recorded states.

Every frame of every episode is restored in the task's env (arm, fingers and object poses
fully determine the image) and captured with the view's camera; nothing is re-simulated.
The frames are written as the sibling collection ``<collection>-<view>``, split by split,
with the source's states, actions, rewards and episode lengths, which is where
:class:`~jepa_agent.data.collection.CollectionDataset` reads a further view
(``views=["side", "wrist"]``). ``--view side --out <new collection>`` re-renders the
recorded view itself, for example without the goal marker the recording showed
(``--out-hide-goal``).

The task, image size and goal-marker setting come from the recording (its manifest and
split sources); a collection written before they were recorded needs ``--task`` and, if
it hid the marker, ``--hide-goal``, and a value that contradicts the recording is
refused. The view the source records (its manifest's ``view``, the side camera for older
collections) is re-rendered at the first and last frame of every episode under the
recording's settings and must match the stored pixels: a mismatch means the settings or
the restore do not reproduce the recording, and the run stops before anything is
written::

    python -m jepa_agent.data.envs.maniskill.render --collection-dir <root>/pushcube/officialtf-0
"""

import argparse
import json
import logging
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.collection import CollectionWriter, Episode, collection_view, view_path
from jepa_agent.data.lerobot import LeRobotV3Reader, collection_out, split_root
from jepa_agent.envs.maniskill.state import TASKS
from jepa_agent.envs.maniskill.wrapper import VIEWS, WRIST_CAMERA, ManiSkillAgentEnv

log = logging.getLogger(__name__)


def splits_of(collection_dir: Path) -> list[Path]:
    """The split datasets of a collection, in its manifest's order (sorted without one)."""
    found = {p.name: p for p in collection_dir.iterdir() if (p / "meta" / "info.json").is_file()}
    manifest = collection_dir / "manifest.json"
    order = json.loads(manifest.read_text()).get("splits", []) if manifest.is_file() else []
    return [found[n] for n in order if n in found] + [
        found[n] for n in sorted(found) if n not in order
    ]


def _files_under(root: Path) -> Iterator[Path]:
    """Every file and folder under ``root``, resolved, linked folders entered too (each
    once, so a link back up the tree ends the walk)."""
    seen: set[Path] = set()
    for folder, dirs, files in os.walk(root, followlinks=True):
        here = Path(folder).resolve()
        if here in seen:
            dirs.clear()
            continue
        seen.add(here)
        yield from ((here / name).resolve() for name in (*dirs, *files))


def recording(reader: LeRobotV3Reader) -> dict[str, Any]:
    """What a split records about how it was made: its task, image size and goal-marker
    setting, each None when the collection does not record it."""
    manifest = reader.sidecar.get("source_manifest", {})
    # every split's sidecar holds the sources of all the collection's splits: read its own
    split = reader.sidecar.get("split", reader.root.name)
    sources = manifest.get("sources", [])
    own = [s for s in sources if s.get("split") == split] or sources
    hide = {s["hide_goal"] for s in own if "hide_goal" in s}
    return {
        "task": manifest.get("env_name"),
        "image_size": manifest.get("conventions", {}).get("image", {}).get("size"),
        "hide_goal": hide.pop() if len(hide) == 1 else None,
    }


def _setting(name: str, given: Any, recorded: Any, default: Any = None) -> Any:
    """``given`` if it agrees with the recording, the recorded value when none is given."""
    if given is not None and recorded is not None and given != recorded:
        raise ValueError(f"{name}={given!r}, but the collection was recorded with {recorded!r}")
    value = recorded if given is None else given
    if value is None and default is None:
        raise ValueError(f"the collection does not record its {name}; pass it")
    return default if value is None else value


def render_split(
    env: ManiSkillAgentEnv,
    check: ManiSkillAgentEnv,
    view: str,
    reader: LeRobotV3Reader,
    episodes: int,
    max_check_mae: float,
    stats: dict[str, Any],
) -> Iterator[Episode]:
    """The split's first ``episodes`` episodes with ``view`` frames from ``env``, checking the
    view the split records, from ``check`` (the recording's settings; may be ``env``
    itself)."""
    spec = TASKS[env.task]
    recorded = collection_view(reader)
    states = reader.column("observation.state")
    actions = reader.column("action")
    rewards = reader.column("reward")
    proprio = reader.column("observation.proprio")
    for e in range(episodes):
        n = reader.valid_counts[e]
        task_states = states[e, :n, : spec.state_dim].numpy().astype(np.float64)
        frames = []
        for t in range(n):
            seed = 0 if t == 0 else None  # an episode starts from a reset
            env.restore(task_states[t], seed=seed)
            frames.append(env.render_view(view))
            if t in (0, n - 1):
                if check is not env:
                    check.restore(task_states[t], seed=seed)
                again = check.render_view(recorded).astype(np.float64)
                stored = reader.frames(e, [t])[0].numpy().astype(np.float64)
                mae = float(np.abs(again - stored).mean())
                stats["max_check_mae"] = max(stats["max_check_mae"], mae)
                if mae > max_check_mae:
                    raise RuntimeError(
                        f"{reader.root} episode {e} frame {t}: the {recorded} view differs from "
                        f"the recording by {mae:.3f} (> {max_check_mae}); check --hide-goal"
                    )
        stats["episodes"] += 1
        stats["frames"] += n
        yield Episode(
            states=states[e, :n],
            actions=actions[e, :n],
            rewards=rewards[e, :n, 0],
            frames=torch.from_numpy(np.stack(frames)),
            proprio=proprio[e, :n],
        )


def render(
    collection_dir: Path,
    task: str | None = None,
    *,
    view: str = "wrist",
    hide_goal: bool | None = None,
    out_hide_goal: bool | None = None,
    image_size: int | None = None,
    max_episodes: int | None = None,
    max_check_mae: float = 0.5,
    out: Path | None = None,
    splits: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write ``view``'s frames of every split of ``collection_dir`` into ``out`` (by default
    the sibling ``<collection>-<view>``) and return the run's report, also saved there as
    ``render.json``. ``task``, ``image_size`` and ``hide_goal`` (the recording hid the goal
    marker) default to what the recording records; ``out_hide_goal`` (default: the same)
    sets whether the rendered frames hide it. The output is one collection of the splits
    rendered in this run: an existing one is refused unless ``overwrite``, and the source
    collection is never an output."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if view == "side" and out is None:
        raise ValueError("Re-rendering the side view writes a new collection: pass out")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be at least 1, got {max_episodes}")
    collection_dir = split_root(collection_out(collection_dir))  # a single split is refused
    sources = [d for d in splits_of(collection_dir) if splits is None or d.name in splits]
    missing = [n for n in splits or () if n not in {d.name for d in sources}]
    if missing or not sources:
        raise ValueError(f"{collection_dir} has no split {missing or 'to render'}")
    readers = [LeRobotV3Reader(d) for d in sources]
    fps = {r.fps for r in readers}
    if len(fps) > 1:
        raise ValueError(f"the splits of {collection_dir} differ in fps: {sorted(fps)}")
    records = [recording(r) for r in readers]
    recorded = {k: {r[k] for r in records} - {None} for k in records[0]}
    for key, values in recorded.items():
        if len(values) > 1:
            raise ValueError(f"the splits of {collection_dir} record different {key}s: {values}")
    task = _setting("task", task, next(iter(recorded["task"]), None))
    image_size = _setting("image_size", image_size, next(iter(recorded["image_size"]), None))
    hide_goal = _setting("hide_goal", hide_goal, next(iter(recorded["hide_goal"]), None), False)
    out_hide_goal = hide_goal if out_hide_goal is None else out_hide_goal
    # the output's own checks (refused if it exists without overwrite, or overlaps the
    # source or a split linked into it) come before the simulator starts
    writer = CollectionWriter(
        TASKS[task],
        task,
        out or view_path(collection_dir / "_", view).parent,
        fps=fps.pop(),  # the rendered collection keeps the source's frame rate
        view=view,
        overwrite=overwrite,
        # every split, selected or not, and every file in them, resolved, also below a
        # linked folder: one linked in from the output would be replaced
        inputs=[
            collection_dir,
            *(d.resolve() for d in splits_of(collection_dir)),
            *(f for d in splits_of(collection_dir) for f in _files_under(d)),
        ],
    )
    report: dict[str, Any] = {
        "source": str(collection_dir),
        "task": task,
        "view": view,
        "hide_goal": hide_goal,
        "out_hide_goal": out_hide_goal,
        "image_size": image_size,
        "camera": dict(WRIST_CAMERA) if view == "wrist" else "the task's human render camera",
        "splits": {},
    }
    began = time.monotonic()
    env = check = None
    try:
        env = ManiSkillAgentEnv(task=task, image_size=image_size, hide_goal=out_hide_goal)
        check = (
            env
            if out_hide_goal == hide_goal
            else ManiSkillAgentEnv(task=task, image_size=image_size, hide_goal=hide_goal)
        )
        for reader in readers:
            split_dir = reader.root
            episodes = min(reader.num_episodes, max_episodes or reader.num_episodes)
            stats: dict[str, Any] = {"episodes": 0, "frames": 0, "max_check_mae": 0.0}
            writer.add_split(
                split_dir.name,
                render_split(env, check, view, reader, episodes, max_check_mae, stats),
                {"path": str(split_dir), "view": view, "hide_goal": out_hide_goal},
            )
            report["splits"][split_dir.name] = stats
            done = sum(s["frames"] for s in report["splits"].values())
            log.info("%s: %s, %.0f frames/s", split_dir, stats, done / (time.monotonic() - began))
        report["seconds"] = round(time.monotonic() - began, 1)
        writer.write(task, extras={"render.json": json.dumps(report, indent=2)})
    except BaseException:
        writer.discard()  # the frames staged so far
        raise
    finally:
        for sim in {id(e): e for e in (env, check) if e is not None}.values():
            sim.close()
    return report


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-dir", type=Path, required=True)
    parser.add_argument("--task", help="The recording's task (default: as recorded)")
    parser.add_argument("--view", default="wrist", choices=VIEWS)
    parser.add_argument(
        "--hide-goal",
        action=argparse.BooleanOptionalAction,
        help="The recording hid the goal marker (default: as recorded, else no)",
    )
    parser.add_argument(
        "--out-hide-goal",
        action=argparse.BooleanOptionalAction,
        help="Render without the marker (default: as recorded)",
    )
    parser.add_argument("--image-size", type=int, help="Default: as recorded")
    parser.add_argument("--max-episodes", type=int, help="Per split (a smoke run)")
    parser.add_argument("--max-check-mae", type=float, default=0.5)
    parser.add_argument("--out", type=Path, help="Default: the sibling <collection>-<view>")
    parser.add_argument("--splits", nargs="+", help="Only these splits (default: all)")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output collection"
    )
    args = parser.parse_args(argv)
    report = render(
        args.collection_dir,
        args.task,
        view=args.view,
        hide_goal=args.hide_goal,
        out_hide_goal=args.out_hide_goal,
        image_size=args.image_size,
        max_episodes=args.max_episodes,
        max_check_mae=args.max_check_mae,
        out=args.out,
        splits=args.splits,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: report[k] for k in ("splits", "seconds")}), flush=True)


if __name__ == "__main__":
    main()

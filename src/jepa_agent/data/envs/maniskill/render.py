"""Render a camera view for an existing ManiSkill collection from its recorded states.

Every frame of every episode is restored in the task's env (arm, fingers and object poses
fully determine the image) and captured with the view's camera; nothing is re-simulated.
The frames are written as the sibling collection ``<collection>-<view>``, split by split,
with the source's states, actions, rewards and episode lengths, which is where
:class:`~jepa_agent.data.collection.CollectionDataset` reads a further view
(``views=["side", "wrist"]``). ``--view side --out <new collection>`` re-renders the
recorded view itself, for example without the goal marker the recording showed
(``--out-hide-goal``).

The view the source records (its manifest's ``view``, the side camera for older
collections) is re-rendered at the first and last frame of every episode under the
recording's settings (``--hide-goal`` when it was recorded without the marker) and must
match the stored pixels: a mismatch means the settings or the restore do not reproduce
the recording, and the run stops before anything is written::

    python -m jepa_agent.data.envs.maniskill.render \\
        --collection-dir <root>/pushcube/officialtf-0 --task maniskill_pushcube --hide-goal
"""

import argparse
import json
import logging
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.collection import (
    CollectionWriter,
    Episode,
    collection_view,
    staging_path,
    view_path,
)
from jepa_agent.data.lerobot import LeRobotV3Reader, collection_out, converting_path
from jepa_agent.envs.maniskill.state import TASKS
from jepa_agent.envs.maniskill.wrapper import VIEWS, WRIST_CAMERA, ManiSkillAgentEnv

log = logging.getLogger(__name__)


def splits_of(collection_dir: Path) -> list[Path]:
    return sorted(p for p in collection_dir.iterdir() if (p / "meta" / "info.json").is_file())


def _restore(env: ManiSkillAgentEnv, states: np.ndarray, t: int) -> None:
    """The sim at frame ``t``: a reset for the episode's first frame, then a restore."""
    if t == 0:
        env.reset(0, states[0])
    else:
        TASKS[env.task].restore(env.env.unwrapped, states[t])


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
            _restore(env, task_states, t)
            frames.append(env.render_view(view))
            if t in (0, n - 1):
                if check is not env:
                    _restore(check, task_states, t)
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
    task: str,
    *,
    view: str = "wrist",
    hide_goal: bool = False,
    out_hide_goal: bool | None = None,
    image_size: int = 224,
    max_episodes: int | None = None,
    max_check_mae: float = 0.5,
    out: Path | None = None,
    splits: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write ``view``'s frames of every split of ``collection_dir`` into ``out`` (by default
    the sibling ``<collection>-<view>``) and return the run's report, also saved there as
    ``render.json``. ``hide_goal``: the recording hid the goal marker; ``out_hide_goal``
    (default: the same): the rendered frames hide it. The output is one collection of the
    splits rendered in this run: an existing one is refused unless ``overwrite``, and the
    source collection is never an output."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if view == "side" and out is None:
        raise ValueError("Re-rendering the side view writes a new collection: pass out")
    out_hide_goal = hide_goal if out_hide_goal is None else out_hide_goal
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be at least 1, got {max_episodes}")
    out = collection_out(out or view_path(collection_dir / "_", view).parent)
    source = collection_dir.resolve()
    # writing out also removes the writer's staging folder and the converter's temp folder
    targets = [p.resolve() for p in (out, staging_path(out), converting_path(out))]
    for target in targets:
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise ValueError(
                f"{target} is, contains or sits inside the source collection "
                f"{collection_dir}; a render never writes over its source"
            )
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"{out} exists; pass --overwrite to replace it (every split not rendered in this "
            "run is lost), or --out for another folder"
        )
    sources = [d for d in splits_of(collection_dir) if splits is None or d.name in splits]
    missing = sorted(set(splits or ()) - {d.name for d in sources})
    if missing or not sources:
        raise ValueError(f"{collection_dir} has no split {missing or 'to render'}")
    for split_dir in sources:  # a split linked in from a folder the render removes
        if any(split_dir.resolve().is_relative_to(t) for t in targets):
            raise ValueError(f"{split_dir} links into {out} or its working folders")
    readers = [LeRobotV3Reader(d) for d in sources]
    fps = {r.fps for r in readers}
    if len(fps) > 1:
        raise ValueError(f"the splits of {collection_dir} differ in fps: {sorted(fps)}")
    env = ManiSkillAgentEnv(task=task, image_size=image_size, hide_goal=out_hide_goal)
    check = (
        env
        if out_hide_goal == hide_goal
        else ManiSkillAgentEnv(task=task, image_size=image_size, hide_goal=hide_goal)
    )
    # the rendered collection keeps the source's frame rate
    writer = CollectionWriter(TASKS[task], task, out, fps=fps.pop(), view=view)
    report: dict[str, Any] = {
        "source": str(collection_dir),
        "task": task,
        "view": view,
        "hide_goal": hide_goal,
        "out_hide_goal": out_hide_goal,
        "camera": dict(WRIST_CAMERA) if view == "wrist" else "the task's human render camera",
        "splits": {},
    }
    began = time.monotonic()
    try:
        for reader in readers:
            split_dir = reader.root
            episodes = min(reader.num_episodes, max_episodes or reader.num_episodes)
            stats: dict[str, Any] = {"episodes": 0, "frames": 0, "max_check_mae": 0.0}
            writer.add_split(
                split_dir.name,
                render_split(env, check, view, reader, episodes, max_check_mae, stats),
                {"path": str(split_dir), "view": view},
            )
            report["splits"][split_dir.name] = stats
            done = sum(s["frames"] for s in report["splits"].values())
            log.info("%s: %s, %.0f frames/s", split_dir, stats, done / (time.monotonic() - began))
        writer.write(task)
    except BaseException:
        writer.discard()  # the frames staged so far
        raise
    finally:
        env.close()
        if check is not env:
            check.close()
    report["seconds"] = round(time.monotonic() - began, 1)
    (out / "render.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-dir", type=Path, required=True)
    parser.add_argument("--task", required=True, help="Registry name of the recording's task")
    parser.add_argument("--view", default="wrist", choices=VIEWS)
    parser.add_argument("--hide-goal", action="store_true", help="The recording hid the marker")
    parser.add_argument(
        "--out-hide-goal",
        action="store_true",
        help="Render without the marker (default: as recorded)",
    )
    parser.add_argument("--image-size", type=int, default=224)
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
        out_hide_goal=args.out_hide_goal or None,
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

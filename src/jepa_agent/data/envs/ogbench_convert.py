"""Convert raw mmbench2 OGBench point-maze collections into the loader layout.

The raw layout and output are identical to the ManiSkill collections (per-regime
``<task>.pt`` TensorDicts + ``<task>-<i>.png`` frame strips -> padded
``states``/``actions``/``rewards``/``proprio`` + per-episode frame files +
``manifest.json``), so the accumulation/writing is the shared ``_Collection``; only
the task-name mapping and the real widths (from
:data:`jepa_agent.envs.ogbench.state.TASKS`) differ.

Usage (``tensordict`` needed to unpickle the raw files: ``uv sync --extra data-mmbench2``)::

    python -m jepa_agent.data.envs.ogbench_convert --raw_root <dir> --task og-point-maze \\
        --regimes expert holdout mixed-a mixed-b zeros --val_root <dir>/val \\
        --out <collections_root>/og-point-maze-1k
"""

import argparse
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

from jepa_agent.data.envs.maniskill_convert import _Collection
from jepa_agent.envs.ogbench.state import TASKS

log = logging.getLogger(__name__)


def env_name_for(task: str) -> str:
    """``og-point-maze`` -> ``ogbench_point_maze`` (the registry name)."""
    if not task.startswith("og-"):
        raise ValueError(f"mmbench2 OGBench tasks start with 'og-', got {task!r}")
    return "ogbench_" + task[len("og-") :].replace("-", "_")


def convert(
    raw_root: Path,
    task: str,
    regimes: Sequence[str],
    out: Path,
    val_root: Path | None = None,
    overwrite: bool = False,
) -> dict:
    env_name = env_name_for(task)
    if env_name not in TASKS:
        raise KeyError(f"{task} -> {env_name} is not a registered OGBench task: {sorted(TASKS)}")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty (pass --overwrite)")
        shutil.rmtree(out)
    # _Collection is duck-typed on the task's state_dim/action_dim; the annotation
    # names ManiSkillTask but OGBenchPointMazeTask satisfies the same shape.
    coll = _Collection(TASKS[env_name], env_name, out)  # type: ignore[arg-type]
    for regime in regimes:
        coll.add_regime(regime, raw_root / regime, task)
    if val_root is not None:
        for regime in regimes:
            coll.add_regime(f"val-{regime}", val_root / regime, task)
    return coll.write(task)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw_root", type=Path, required=True, help="directory holding the regime dirs")
    p.add_argument("--task", required=True, help="mmbench2 task name, e.g. og-point-maze")
    p.add_argument(
        "--regimes",
        nargs="+",
        default=["expert", "holdout", "mixed-a", "mixed-b", "zeros"],
        help="regime dirs to concatenate, in this order (it fixes the episode numbering)",
    )
    p.add_argument(
        "--val_root",
        type=Path,
        default=None,
        help="second root with the same regimes, appended as val-<regime> splits",
    )
    p.add_argument("--out", type=Path, required=True, help="collection directory to write")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    convert(args.raw_root, args.task, args.regimes, args.out, args.val_root, args.overwrite)


if __name__ == "__main__":
    main()

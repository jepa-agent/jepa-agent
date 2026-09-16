"""Convert raw mmbench2 OGBench point-maze collections into the collection layout.

Same raw format and conversion as the ManiSkill collections
(:mod:`jepa_agent.data.mmbench2`); only the task-name mapping and the real widths
(:data:`jepa_agent.envs.ogbench.state.TASKS`) differ. The cube collection comes from
LeWM's HDF5 file instead: :mod:`jepa_agent.data.envs.ogbench_cube_convert`.

Usage (``tensordict`` is needed to unpickle the raw files: ``uv sync --extra data-mmbench2``)::

    python -m jepa_agent.data.envs.ogbench_convert --raw_root <dir> --task og-point-maze \\
        --regimes expert holdout mixed-a mixed-b zeros --val_root <dir>/val \\
        --out <collections_root>/<collection>
"""

import logging
from collections.abc import Sequence
from pathlib import Path

from jepa_agent.data.mmbench2 import arg_parser, convert_mmbench2
from jepa_agent.envs.ogbench.state import TASKS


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
    return convert_mmbench2(
        TASKS[env_name], env_name, raw_root, task, regimes, out, val_root, overwrite
    )


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = arg_parser(__doc__ or "", "og-point-maze").parse_args(argv)
    convert(args.raw_root, args.task, args.regimes, args.out, args.val_root, args.overwrite)


if __name__ == "__main__":
    main()

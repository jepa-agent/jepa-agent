"""Convert raw mmbench2 ManiSkill collections into the collection layout.

The raw regime format and the conversion are :mod:`jepa_agent.data.mmbench2`; the
output layout is :mod:`jepa_agent.data.collection`. The task's real action/state
widths come from :data:`jepa_agent.envs.maniskill.state.TASKS` — the same table the
env and the loader use — so a misdeclared width fails here rather than being baked
into a manifest.

Usage (``tensordict`` is needed to unpickle the raw files: ``uv sync --extra data-mmbench2``)::

    python -m jepa_agent.data.envs.maniskill_convert --raw_root <dir> --task ms-pick-cube \\
        --regimes expert holdout mixed-a mixed-b zeros --val_root <dir>/val \\
        --out <collections_root>/<collection>
"""

import logging
from collections.abc import Sequence
from pathlib import Path

from jepa_agent.data.mmbench2 import arg_parser, convert_mmbench2
from jepa_agent.envs.maniskill.state import TASKS


def env_name_for(task: str) -> str:
    """``ms-pull-cube-tool`` -> ``maniskill_pullcubetool`` (the registry name)."""
    if not task.startswith("ms-"):
        raise ValueError(f"mmbench2 ManiSkill tasks start with 'ms-', got {task!r}")
    return "maniskill_" + task[len("ms-") :].replace("-", "")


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
        raise KeyError(f"{task} -> {env_name} is not a registered ManiSkill task: {sorted(TASKS)}")
    return convert_mmbench2(
        TASKS[env_name], env_name, raw_root, task, regimes, out, val_root, overwrite
    )


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = arg_parser(__doc__ or "", "ms-pick-cube").parse_args(argv)
    convert(args.raw_root, args.task, args.regimes, args.out, args.val_root, args.overwrite)


if __name__ == "__main__":
    main()

"""The paper's OGBench Cube data pipeline and its >=4 cm success split.

The paper's Cube runs (Table 1, "Cube (80k)") differ from ``main``'s Cube
defaults in two data details, kept here so the paper configs reproduce them
without changing the shared loader:

- Actions are normalized with the mean and population std over the training
  split only (terminal zero actions included). Planning then reads the same
  statistics from the training split, whichever split supplies its goals.
- Frames use the ImageNet mean and std, the normalization of LeWM's Cube models.

``python projects/svreg/svreg_cube.py <run>/plan_cem/seed100 ...`` prints the
success rate over all goals and over the goals whose cube moves at least 4 cm
(the paper's two Cube columns), from each run's ``task_spec.npz`` and the
per-task verdicts that ``save_task_success=true`` writes to ``logs.json``.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from jepa_agent.data.envs.ogbench import load_ogbench_slice_train_val
from jepa_agent.envs.ogbench.state import CUBE_BLOCK_SLICE, CUBE_SUCCESS_DIST


def imagenet_transform(img_size: int = 224) -> transforms.Compose:
    """Resize, center crop and normalize with the ImageNet mean and std."""
    return transforms.Compose(
        [
            transforms.Resize(img_size, antialias=True),
            transforms.CenterCrop(img_size),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_cube_paper_train_val(
    transform: Callable | None,
    env_name: str,
    data_path: str,
    val_split: str = "val",
    n_rollout: int | None = None,
    normalize_action: bool = True,
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``train`` split and ``val_split`` of a Cube collection, both with
    actions normalized by the training split's statistics (states and proprio
    stay raw). The other arguments are those of ``load_ogbench_slice_train_val``."""
    if not normalize_action:
        raise ValueError("the paper's Cube runs normalize actions")
    slicers, datasets = load_ogbench_slice_train_val(
        transform,
        env_name,
        data_path,
        n_rollout=n_rollout,
        normalize_action=False,
        train_splits=("train",),
        val_splits=(val_split,),
        num_hist=num_hist,
        num_pred=num_pred,
        frameskip=frameskip,
    )
    actions = datasets["train"].valid_rows(datasets["train"].actions).double()
    mean = actions.mean(dim=0)
    std = (actions.square().mean(dim=0) - mean.square()).clamp_min(1e-12).sqrt()
    for dataset in datasets.values():
        dataset.set_normalization_stats(
            action=(mean.float(), std.float()),
            state=(torch.zeros(dataset.state_dim), torch.ones(dataset.state_dim)),
            proprio=(torch.zeros(dataset.proprio_dim), torch.ones(dataset.proprio_dim)),
        )
    return slicers, datasets


def success_split(run_dir: Path) -> dict[str, Any]:
    """Success over all goals and over goals whose cube moves >= 4 cm."""
    with np.load(run_dir / "task_spec.npz", allow_pickle=False) as spec:
        start, goal = spec["state_0"], spec["state_g"]
    displacement = np.linalg.norm(goal[:, CUBE_BLOCK_SLICE] - start[:, CUBE_BLOCK_SLICE], axis=1)
    final = None
    for line in (run_dir / "logs.json").read_text().splitlines():
        record = json.loads(line) if line.strip() else {}
        if "final_eval/task_success" in record:
            final = record
    if final is None:
        raise ValueError(
            f"{run_dir}: no final_eval/task_success (plan with save_task_success=true)"
        )
    success = np.asarray(final["final_eval/task_success"], dtype=bool)
    if success.shape != displacement.shape:
        raise ValueError(f"{run_dir}: {success.shape} verdicts for {displacement.shape} tasks")
    moves = displacement >= CUBE_SUCCESS_DIST
    return {
        "all": float(success.mean()),
        "ge_4cm": float(success[moves].mean()),
        "n_ge_4cm": int(moves.sum()),
        "n": len(success),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dirs", type=Path, nargs="+", help="planning run directories")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        print(run_dir, json.dumps(success_split(run_dir)))


if __name__ == "__main__":
    main()

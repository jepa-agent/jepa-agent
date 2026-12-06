"""The paper's OGBench Cube data pipeline and its >=4 cm success split.

The paper's Cube runs (Table 1, "Cube (80k)") differ from ``main``'s Cube
defaults in two data details, kept here so the paper configs reproduce them
without changing the shared loader:

- Actions are normalized with the mean and population std over the training
  split only (terminal zero actions included). The checkpoint carries them, and
  planning and resume hand them back as ``norm_stats``, whichever split supplies
  the goals; a checkpoint from before they were recorded takes
  ``+dataset.stats_from=train``, the only rule this loader knows.
- Frames use the ImageNet mean and std, the normalization of LeWM's Cube models.

Planning uses the paper's goals (task source ``cube_recorded``, registered on
import): start and goal are a stored state and the stored state 25 env steps
later in the same episode, drawn episode-balanced with ``numpy``'s
``default_rng(seed)``, and the agent sees the stored goal frame. ``main``'s
``dset`` source would instead replay the stored actions in the simulator and
show the frame it renders, which drifts from the stored goal under MuJoCo
versions other than the one that recorded the data.

``python projects/svreg/svreg_cube.py <run>/plan_cem/seed100 ...`` prints the
success rate over all goals and over the goals whose cube moves at least 4 cm
(the paper's two Cube columns), from each run's ``task_spec.npz`` and the
per-task verdicts that ``save_task_success=true`` writes to ``logs.json``.
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from jepa_agent.agents.base import ObsGoal
from jepa_agent.data.envs.ogbench import load_ogbench_slice_train_val
from jepa_agent.data.stats import by_kind, check_stats_source, identity_stats, resolve_stats
from jepa_agent.envs.ogbench.state import CUBE_BLOCK_SLICE, CUBE_SUCCESS_DIST
from jepa_agent.planning.tasks import TASK_SOURCES, TaskContext, TaskSpec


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
    stats_from: str = "train",
    norm_stats: Mapping[str, Any] | None = None,
    frame_cache: bool = False,
    frozen_features: str | None = None,
    window_stride: int = 1,
    views: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``train`` split and ``val_split`` of a Cube collection, both with
    actions normalized by the training split's statistics (states and proprio
    stay raw). A checkpoint's ``norm_stats`` are adopted instead, with a warning
    when they differ (:mod:`jepa_agent.data.stats`); ``stats_from`` accepts only
    ``"train"``, the paper's rule. The other arguments are those of
    ``load_ogbench_slice_train_val``."""
    if not normalize_action:
        raise ValueError("the paper's Cube runs normalize actions")
    check_stats_source(stats_from, ("train",))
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
        frame_cache=frame_cache,
        frozen_features=frozen_features,
        window_stride=window_stride,
        views=views,
    )
    train: Any = datasets["train"]  # a CollectionDataset: the statistics attributes
    actions = train.valid_rows(train.actions).double()
    mean = actions.mean(dim=0)
    std = (actions.square().mean(dim=0) - mean.square()).clamp_min(1e-12).sqrt()
    computed = identity_stats(train.action_dim, train.state_dim, train.proprio_dim)
    computed["action_mean"], computed["action_std"] = mean.float(), std.float()
    stats = by_kind(resolve_stats(computed, norm_stats, "cube"))
    for dataset in datasets.values():
        dataset.set_normalization_stats(**stats)
    return slicers, datasets


def from_cube_recorded(ctx: TaskContext) -> TaskSpec:
    """The paper's Cube goals: stored (start, start + goal_H) state pairs of the
    planning split, episode-balanced under ``default_rng(seed)``, with the
    stored goal frame shown to the agent."""
    dset: Any = ctx.dset
    if dset is None or ctx.goal_H <= 0 or ctx.goal_H % ctx.frameskip:
        raise ValueError("cube_recorded needs a dataset and goal_H divisible by frameskip")
    candidates: list[tuple[int, int, int]] = []  # (episode, start, row in the split)
    row = 0
    for episode in range(len(dset)):
        length = dset.get_seq_length(episode)
        candidates += [(episode, start, row + start) for start in range(length - ctx.goal_H)]
        row += length
    rng = np.random.default_rng(ctx.seed)
    by_episode: dict[int, list[int]] = {}
    for index, (episode, _start, _row) in enumerate(candidates):
        by_episode.setdefault(episode, []).append(index)
    remaining = {e: rng.permutation(ids).tolist() for e, ids in by_episode.items()}
    picked: list[int] = []
    while len(picked) < ctx.n_evals:
        episodes = np.array(sorted(e for e, ids in remaining.items() if ids))
        if not len(episodes):
            raise ValueError("cube_recorded ran out of distinct start/goal pairs")
        for episode in rng.permutation(episodes):
            picked.append(int(remaining[int(episode)].pop()))
            if len(picked) == ctx.n_evals:
                break
    chosen = sorted((candidates[i] for i in picked), key=lambda c: c[2])
    steps = ctx.goal_H // ctx.frameskip
    frames, proprios, actions = [], [], []
    for episode, start, _row in chosen:
        goal = start + ctx.goal_H
        reader, local = dset._episodes[episode]  # the raw stored frame, before any transform
        frames.append(reader.frames(local, [goal]).numpy())
        proprio = dset.proprios[episode, goal : goal + 1] * dset.proprio_std + dset.proprio_mean
        proprios.append(proprio.float().numpy())
        actions.append(dset.actions[episode, start:goal].reshape(steps, -1))
    return TaskSpec(
        env_name=ctx.env_name,
        state_0=np.stack([dset.states[e, s].numpy() for e, s, _ in chosen]),
        state_g=np.stack([dset.states[e, s + ctx.goal_H].numpy() for e, s, _ in chosen]),
        params=[{} for _ in chosen],
        goal=ObsGoal({"visual": np.stack(frames), "proprio": np.stack(proprios)}),
        goal_H=ctx.goal_H,
        gt_actions=torch.stack(actions),
    )


TASK_SOURCES["cube_recorded"] = from_cube_recorded


def success_split(run_dir: Path) -> dict[str, Any]:
    """Success over all goals and over goals whose cube moves >= 4 cm (None when
    no goal does)."""
    with np.load(run_dir / "task_spec.npz", allow_pickle=False) as spec:
        env_name = json.loads(str(spec["meta"]))["env_name"]
        start, goal = spec["state_0"], spec["state_g"]
    if env_name != "ogbench_cube_single":
        raise ValueError(f"{run_dir}: a {env_name} task spec, not Cube")
    if start.ndim != 2 or start.shape != goal.shape or start.shape[1] != 41:
        raise ValueError(f"{run_dir}: not a Cube task spec ({start.shape}, {goal.shape})")
    displacement = np.linalg.norm(goal[:, CUBE_BLOCK_SLICE] - start[:, CUBE_BLOCK_SLICE], axis=1)
    if not np.isfinite(displacement).all():
        raise ValueError(f"{run_dir}: non-finite cube positions in the task spec")
    final = None
    for line in (run_dir / "logs.json").read_text().splitlines():
        record = json.loads(line) if line.strip() else {}
        if "final_eval/task_success" in record:
            final = record
    if final is None:
        raise ValueError(f"{run_dir}: no per-task verdicts; plan with save_task_success=true")
    verdicts = final["final_eval/task_success"]
    if not all(isinstance(v, bool) for v in verdicts):
        raise ValueError(f"{run_dir}: task_success must hold booleans")
    success = np.asarray(verdicts, dtype=bool)
    if success.shape != displacement.shape:
        raise ValueError(f"{run_dir}: {success.shape} verdicts for {displacement.shape} tasks")
    if not np.isclose(success.mean(), final["final_eval/success_rate"]):
        raise ValueError(f"{run_dir}: task_success disagrees with the success rate")
    moves = displacement >= CUBE_SUCCESS_DIST
    return {
        "all": float(success.mean()),
        "ge_4cm": float(success[moves].mean()) if moves.any() else None,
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

"""PushT dataset segments: agent-block contact and block displacement.

``task_source=dset`` draws planning tasks from ``goal_H``-step segments of the
dataset. Two measures say whether such a segment asks for manipulation at all
(issue #19): the share of its frames in which the agent disc touches the block,
and how far the block moves between the segment's first and last state. This
script reports both per split, over every segment of ``goal_H`` env steps (one
per start frame), from each split dataset's states alone (the LeRobot v3.0
``observation.state`` column); no frames are decoded.

Contact and the block's distances are the env's own measures
(``PushTAgentEnv.measure``, ``docs/envs/pusht.md``), one env per block shape, so
the numbers here and the planner's segment filters share one definition.

``--segments`` adds pre-sampled task pools (``plan_targets.pkl`` files as
``task_source=segments`` reads them, one ``goal_H`` segment each) as further
columns, so the tasks a project plans on can be read against its training data.

The JSON report (``--out``) also carries the sha256 of every input file read,
contact by frame index, the start frames of the contact-free segments, and the
contact figures with the goal frame left out.

Usage::

    python scripts/diagnostics/pusht_segment_stats.py                      # $DATASET_DIR/pusht_noise
    python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pushobj \
        --segments $DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl --out stats.json
"""

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from jepa_agent.hub import resolve_data_path

PERCENTILES = (5, 50, 95)
SEGMENT_MEASURES = (
    "contact_ratio",
    "contact_ratio_without_goal",
    "start_frame",
    "block_translation",
    "block_rotation",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def env_for(shape: str, envs: dict[str, Any]) -> Any:
    """One ``PushTAgentEnv`` per block shape, built on first use: its ``measure``
    owns the contact geometry and the block's distances (``docs/envs/pusht.md``)."""
    if shape not in envs:
        # pygame: run headless with SDL_VIDEODRIVER=dummy
        from jepa_agent.envs.pusht import PushTAgentEnv

        envs[shape] = PushTAgentEnv(shape=shape)
    return envs[shape]


def segment_measures(env: Any, states: np.ndarray, goal_h: int) -> dict[str, np.ndarray]:
    """One value per segment of ``goal_h`` env steps: start frame ``s`` in
    ``[0, T - goal_h)``, goal frame ``s + goal_h``. Contact comes from the env's
    per-frame ``contact`` measure (the goal does not enter it) and is counted over
    the ``goal_h + 1`` frames from the start through the goal
    (``contact_ratio_without_goal``: the ``goal_h`` frames before it); the
    block's translation and rotation are the env's ``block_distance`` and
    ``block_rotation`` of each start against its goal frame; ``start_frame`` is
    the segment's start index in the trajectory."""
    n = len(states) - goal_h
    if n <= 0:
        return {k: np.zeros(0) for k in SEGMENT_MEASURES}
    starts = np.arange(n)
    ends = starts + goal_h
    contact = np.asarray(env.measure(states, states[0])["contact"], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(contact)])
    pair = env.measure(states[starts], states[ends])
    return {
        "contact_ratio": (cum[ends + 1] - cum[starts]) / (goal_h + 1),
        "contact_ratio_without_goal": (cum[ends] - cum[starts]) / goal_h,
        "start_frame": starts.astype(np.float64),
        "block_translation": np.asarray(pair["block_distance"], dtype=np.float64),
        "block_rotation": np.asarray(pair["block_rotation"], dtype=np.float64),
    }


def load_split(root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Padded ``(N, T_max, 5)`` states, per-episode lengths, per-episode block shapes."""
    # only the split datasets need it; the measures and their tests do not
    from jepa_agent.data.lerobot import LeRobotV3Reader

    reader = LeRobotV3Reader(root)
    states = reader.column("observation.state").double().numpy()
    lengths = np.asarray(reader.valid_counts, dtype=np.int64)
    shapes = reader.episode_field("shape")
    if len(shapes) != len(states) or None in shapes:
        shapes = ["T"] * len(states)
    return states, lengths, shapes


def aggregate(
    trajs: list[tuple[np.ndarray, str]], goal_h: int, envs: dict[str, Any], episodes: int
) -> dict[str, Any]:
    """Measures over every ``goal_h`` segment of each ``(states, shape)``
    trajectory, pooled: counts, the frame-level contact share overall, by
    frame index and from each frame index on, the share of contact-free
    segments with and without the goal frame, the start frames of the
    contact-free ones, and mean and percentiles per measure."""
    per_traj = []
    frames = 0
    longest = max(len(traj) for traj, _ in trajs)
    in_contact, present = np.zeros(longest), np.zeros(longest)
    for traj, shape in trajs:
        env = env_for(shape, envs)
        frames += len(traj)
        contact = np.asarray(env.measure(traj, traj[0])["contact"], dtype=np.float64)
        in_contact[: len(traj)] += contact
        present[: len(traj)] += 1
        per_traj.append(segment_measures(env, traj, goal_h))
    measures = {k: np.concatenate([m[k] for m in per_traj]) for k in per_traj[0]}
    no_contact = measures["contact_ratio"] == 0
    out: dict[str, Any] = {
        "episodes": episodes,
        "frames": frames,
        "segments": len(no_contact),
        "frame_contact_share": float(in_contact.sum() / frames),
        "no_contact_segment_share": float(no_contact.mean()),
        "no_contact_segment_share_without_goal": float(
            (measures["contact_ratio_without_goal"] == 0).mean()
        ),
        # share of the trajectories still running at frame t that touch the block there
        "contact_share_by_frame": [
            round(float(c / n), 4) for c, n in zip(in_contact, present, strict=True)
        ],
        # share of all frames at index t or later that are in contact, pooled
        # over trajectories (not the mean of the by-frame shares above, which
        # weighs a late frame of the few long episodes like an early one)
        "contact_share_from_frame": [
            round(float(c / n), 4)
            for c, n in zip(
                np.cumsum(in_contact[::-1])[::-1], np.cumsum(present[::-1])[::-1], strict=True
            )
        ],
        "no_contact_start_frame": {
            f"p{q}": float(np.percentile(measures["start_frame"][no_contact], q))
            for q in PERCENTILES
        }
        if no_contact.any()
        else None,
    }
    for name, values in measures.items():
        out[name] = {
            "mean": float(values.mean()),
            **{f"p{q}": float(np.percentile(values, q)) for q in PERCENTILES},
        }
    return out


def split_stats(root: Path, goal_h: int, envs: dict[str, Any]) -> dict[str, Any]:
    states, lengths, shapes = load_split(root)
    trajs = [(ep[:n], shape) for ep, n, shape in zip(states, lengths, shapes, strict=True)]
    out = aggregate(trajs, goal_h, envs, episodes=len(lengths))
    files = [*sorted(root.glob("data/*/*.parquet")), root / "meta" / "jepa_agent.json"]
    out["inputs"] = {f.relative_to(root).as_posix(): sha256(f) for f in files if f.exists()}
    return out


def segments_stats(path: Path, envs: dict[str, Any]) -> dict[str, Any]:
    """A pre-sampled task pool: every entry is one segment of ``traj_len``
    steps, ``states`` holding ``traj_len + 1`` frames, as ``task_source=segments``
    replays it."""
    # SECURITY: pickle executes code on load; self-produced files only.
    with open(path, "rb") as f:
        data = pickle.load(f)
    goal_h = int(data["traj_len"])
    trajs = [
        (np.asarray(seg["states"], dtype=np.float64), str(seg.get("shape", data.get("shape", "T"))))
        for seg in data["segments"]
    ]
    episodes = len({seg.get("ep_idx", i) for i, seg in enumerate(data["segments"])})
    out = aggregate(trajs, goal_h, envs, episodes=episodes)
    # every pool segment is its own trajectory, starting at its frame 0
    del out["no_contact_start_frame"], out["start_frame"]
    out["goal_H"] = goal_h
    out["seed"] = data.get("seed")  # the pool sampler's seed, when it recorded one
    out["inputs"] = {path.name: sha256(path)}
    return out


def _dist(entry: dict[str, float], unit: str, digits: int) -> str:
    return (
        f"{entry['mean']:.{digits}f} {unit} (median {entry['p50']:.{digits}f}, "
        f"5-95% {entry['p5']:.{digits}f}-{entry['p95']:.{digits}f})"
    )


def markdown(report: dict[str, Any]) -> str:
    splits = list(report["splits"])
    rows = [
        ("episodes", lambda s: f"{s['episodes']:,}"),
        ("frames", lambda s: f"{s['frames']:,}"),
        ("segments", lambda s: f"{s['segments']:,} of {s.get('goal_H', report['goal_H'])} steps"),
        ("contact ratio, mean over segments", lambda s: f"{s['contact_ratio']['mean']:.2f}"),
        ("frames with agent-block contact", lambda s: f"{s['frame_contact_share']:.0%}"),
        ("segments with no contact", lambda s: f"{s['no_contact_segment_share']:.1%}"),
        (
            "segments with no contact, goal frame left out",
            lambda s: f"{s['no_contact_segment_share_without_goal']:.1%}",
        ),
        ("block translation start to goal", lambda s: _dist(s["block_translation"], "px", 1)),
        ("block rotation start to goal", lambda s: _dist(s["block_rotation"], "rad", 2)),
    ]
    lines = ["| | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(report["splits"][s]) for s in splits) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-path",
        default=os.path.join(os.environ.get("DATASET_DIR", "data"), "pusht_noise"),
        help="dataset root with train/ and val/ (default: $DATASET_DIR/pusht_noise)",
    )
    parser.add_argument("--goal-H", type=int, default=25, help="segment length in env steps")
    parser.add_argument(
        "--segments",
        type=Path,
        nargs="*",
        default=[],
        help="plan_targets.pkl task pools to add as columns, named by their split directory",
    )
    parser.add_argument("--out", type=Path, help="also write the report as JSON here")
    args = parser.parse_args()
    root = resolve_data_path(args.data_path)
    envs: dict[str, Any] = {}
    columns = {split: split_stats(root / split, args.goal_H, envs) for split in ("train", "val")}
    for path in args.segments:
        # a pool copied into a split dataset's meta/jepa_agent/ is named by the split
        split_dir = path.parents[2] if path.parent.name == "jepa_agent" else path.parent
        columns[split_dir.name] = segments_stats(path, envs)
    for env in envs.values():
        env.close()
    report: dict[str, Any] = {"data_path": str(root), "goal_H": args.goal_H, "splits": columns}
    text = markdown(report)
    print(text, end="")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

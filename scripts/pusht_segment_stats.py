"""PushT dataset segments: agent-block contact and block displacement.

``task_source=dset`` draws planning tasks from ``goal_H``-step segments of the
dataset. Two measures say whether such a segment asks for manipulation at all
(issue #19): the share of its frames in which the agent disc touches the block,
and how far the block moves between the segment's first and last state. This
script reports both per split, over every segment of ``goal_H`` env steps (one
per start frame), from ``states.pth`` alone; no frames are decoded.

A frame is in contact when the agent centre lies within the agent radius plus a
one-pixel tolerance of the block's polygons (the simulator's collision slop
keeps touching bodies a fraction of a pixel apart). Geometry and radius are read
from the env's own pymunk bodies, so other block shapes work unchanged.

Usage::

    python scripts/pusht_segment_stats.py                      # $DATASET_DIR/pusht_noise
    python scripts/pusht_segment_stats.py --goal-H 50 --out stats.json
"""

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.hub import resolve_data_path

#: touching bodies sit a fraction of a pixel apart under pymunk's collision slop
CONTACT_TOL = 1.0
PERCENTILES = (5, 50, 95)


def point_polygon_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each ``(n, 2)`` point to a convex polygon; 0 inside it."""
    ab = np.roll(poly, -1, axis=0) - poly  # (k, 2) edges
    ap = points[:, None, :] - poly[None]  # (n, k, 2)
    t = np.clip((ap * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    nearest = poly[None] + t[..., None] * ab[None]
    edge_dist = np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)
    cross = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]
    inside = (cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)
    return np.where(inside, 0.0, edge_dist)


def block_geometry(shape: str) -> tuple[list[np.ndarray], float]:
    """The block's convex pieces in body coordinates and the agent radius, from
    the env's own pymunk bodies."""
    from jepa_agent.envs.pusht.env import PushTEnv

    env = PushTEnv(shape=shape)
    env.reset(seed=0)  # the bodies exist from the first reset on
    pieces = [
        np.array([tuple(v) for v in s.get_vertices()], dtype=np.float64) for s in env.block.shapes
    ]
    radius = float(next(iter(env.agent.shapes)).radius)
    env.close()
    return pieces, radius


def contact_mask(states: np.ndarray, pieces: list[np.ndarray], radius: float) -> np.ndarray:
    """Per frame of ``(T, >=5)`` states ``[agent_x, agent_y, block_x, block_y,
    angle, ...]``: is the agent disc touching the block?"""
    agent, block, angle = states[:, :2], states[:, 2:4], states[:, 4]
    c, s = np.cos(angle), np.sin(angle)
    rel = agent - block  # the agent centre in the block's body frame
    local = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=-1)
    gap = np.full(len(states), np.inf)
    for poly in pieces:
        gap = np.minimum(gap, point_polygon_distance(local, poly))
    return gap <= radius + CONTACT_TOL


def segment_measures(states: np.ndarray, contact: np.ndarray, goal_h: int) -> dict[str, np.ndarray]:
    """One value per segment of ``goal_h`` env steps: start frame ``s`` in
    ``[0, T - goal_h)``, goal frame ``s + goal_h``; contact is counted over the
    ``goal_h`` frames from the start up to the goal."""
    n = len(states) - goal_h
    if n <= 0:
        return {k: np.zeros(0) for k in ("contact_ratio", "block_translation", "block_rotation")}
    starts = np.arange(n)
    ends = starts + goal_h
    cum = np.concatenate([[0.0], np.cumsum(contact, dtype=np.float64)])
    angle = states[:, 4]
    return {
        "contact_ratio": (cum[ends] - cum[starts]) / goal_h,
        "block_translation": np.linalg.norm(states[ends, 2:4] - states[starts, 2:4], axis=-1),
        "block_rotation": np.abs((angle[ends] - angle[starts] + np.pi) % (2 * np.pi) - np.pi),
    }


def load_split(root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Padded ``(N, T_max, 5)`` states, per-episode lengths, per-episode block shapes."""
    states = torch.load(root / "states.pth", weights_only=True).double().numpy()
    with open(root / "seq_lengths.pkl", "rb") as f:
        lengths = np.asarray(pickle.load(f), dtype=np.int64)
    shapes_file = root / "shapes.pkl"
    if shapes_file.exists():
        with open(shapes_file, "rb") as f:
            shapes = list(pickle.load(f))
    else:
        shapes = ["T"] * len(states)
    return states, lengths, shapes


def split_stats(root: Path, goal_h: int, geometry: dict[str, Any]) -> dict[str, Any]:
    states, lengths, shapes = load_split(root)
    per_episode = []
    frames_in_contact = 0
    for ep_states, length, shape in zip(states, lengths, shapes, strict=True):
        if shape not in geometry:
            geometry[shape] = block_geometry(shape)
        pieces, radius = geometry[shape]
        traj = ep_states[:length]
        contact = contact_mask(traj, pieces, radius)
        frames_in_contact += int(contact.sum())
        per_episode.append(segment_measures(traj, contact, goal_h))
    measures = {k: np.concatenate([m[k] for m in per_episode]) for k in per_episode[0]}
    out: dict[str, Any] = {
        "episodes": len(lengths),
        "frames": int(lengths.sum()),
        "segments": len(measures["contact_ratio"]),
        "frame_contact_share": frames_in_contact / int(lengths.sum()),
        "no_contact_segment_share": float((measures["contact_ratio"] == 0).mean()),
    }
    for name, values in measures.items():
        out[name] = {
            "mean": float(values.mean()),
            **{f"p{q}": float(np.percentile(values, q)) for q in PERCENTILES},
        }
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
        (f"segments of {report['goal_H']} steps", lambda s: f"{s['segments']:,}"),
        ("contact ratio, mean over segments", lambda s: f"{s['contact_ratio']['mean']:.2f}"),
        ("frames with agent-block contact", lambda s: f"{s['frame_contact_share']:.0%}"),
        ("segments with no contact", lambda s: f"{s['no_contact_segment_share']:.0%}"),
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
    parser.add_argument("--out", type=Path, help="also write the report as JSON here")
    args = parser.parse_args()
    root = resolve_data_path(args.data_path)
    geometry: dict[str, Any] = {}
    report: dict[str, Any] = {
        "data_path": str(root),
        "goal_H": args.goal_H,
        "contact_tolerance_px": CONTACT_TOL,
        "splits": {
            split: split_stats(root / split, args.goal_H, geometry) for split in ("train", "val")
        },
    }
    text = markdown(report)
    print(text, end="")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

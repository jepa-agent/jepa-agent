"""scripts/diagnostics/pusht_segment_stats.py: per-segment aggregation of an env's
measures, on a stub env; the contact geometry itself is the env's
(tests/envs/test_pusht.py)."""

import hashlib
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "pusht_segment_stats",
    Path(__file__).resolve().parents[1] / "scripts" / "diagnostics" / "pusht_segment_stats.py",
)
assert _spec is not None and _spec.loader is not None
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


class StubEnv:
    """``measure`` as PushT shapes it: contact is a per-frame indicator of the
    state alone (here: agent x above 0), the block's distance and rotation are
    taken against the goal state."""

    def measure(self, state, task):
        cur = np.asarray(state, dtype=np.float64)
        goal = np.asarray(task, dtype=np.float64)
        return {
            "goal_distance": np.linalg.norm(goal[..., :4] - cur[..., :4], axis=-1),
            "block_distance": np.linalg.norm(goal[..., 2:4] - cur[..., 2:4], axis=-1),
            "block_rotation": np.abs((goal[..., 4] - cur[..., 4] + np.pi) % (2 * np.pi) - np.pi),
            "contact": (cur[..., 0] > 0).astype(np.float64),
        }


def test_segment_measures_count_contact_and_block_motion():
    # 6 frames, goal_H=4: starts 0 and 1, goals 4 and 5; contact (agent x > 0) on
    # frames 0, 1 and 4, counted over the 5 frames from start through goal, so
    # 3 of 5 and 2 of 5; the block moves 3 px per frame along x and turns 0.1
    # rad per frame.
    t = np.arange(6, dtype=np.float64)
    agent_x = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    states = np.stack([agent_x, t * 0, 3.0 * t, t * 0, 0.1 * t], axis=1)
    out = stats.segment_measures(StubEnv(), states, goal_h=4)
    np.testing.assert_allclose(out["contact_ratio"], [3 / 5, 2 / 5])
    # without the goal frame: frames 0-3 (2 of 4) and 1-4 (2 of 4)
    np.testing.assert_allclose(out["contact_ratio_without_goal"], [2 / 4, 2 / 4])
    np.testing.assert_allclose(out["start_frame"], [0, 1])
    np.testing.assert_allclose(out["block_translation"], [12.0, 12.0])
    np.testing.assert_allclose(out["block_rotation"], [0.4, 0.4])
    assert all(len(v) == 0 for v in stats.segment_measures(StubEnv(), states[:4], 4).values())


def test_aggregate_pools_segments_and_shares():
    t = np.arange(7, dtype=np.float64)
    touching = np.stack([t * 0 + 1, t * 0, 2.0 * t, t * 0, t * 0], axis=1)  # always in contact
    apart = np.stack([t * 0 - 1, t * 0, t * 0, t * 0, t * 0], axis=1)  # never, and the block rests
    envs = {"T": StubEnv()}
    out = stats.aggregate([(touching, "T"), (apart, "T")], goal_h=3, envs=envs, episodes=2)
    assert out["episodes"] == 2 and out["frames"] == 14 and out["segments"] == 8
    assert out["frame_contact_share"] == 0.5
    assert out["no_contact_segment_share"] == 0.5
    assert out["contact_ratio"]["mean"] == 0.5
    assert out["block_translation"]["mean"] == 3.0  # 6 px for the moving episode, 0 for the other
    assert out["block_translation"]["p95"] == 6.0
    assert out["contact_share_by_frame"] == [0.5] * 7
    # the resting episode's four segments start at frames 0-3
    assert out["no_contact_start_frame"] == pytest.approx({"p5": 0.15, "p50": 1.5, "p95": 2.85})


def test_goal_frame_and_frame_index_figures():
    # Contact only at frame 3, the first touch: the window ending there counts as a
    # contact segment only when its goal frame counts.
    agent_x = np.array([-1.0, -1.0, -1.0, 1.0, -1.0])
    traj = np.stack([agent_x] + [np.zeros(5)] * 4, axis=1)
    short = traj[:3]  # still running at frames 0-2 only
    out = stats.aggregate([(traj, "T"), (short, "T")], goal_h=3, envs={"T": StubEnv()}, episodes=2)
    assert out["segments"] == 2  # starts 0 and 1 of the long trajectory
    assert out["no_contact_segment_share"] == 0.0
    assert out["no_contact_segment_share_without_goal"] == 0.5  # the start-0 window
    assert out["contact_share_by_frame"] == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert out["no_contact_start_frame"] is None


def test_contact_share_from_frame_pools_frames_of_unequal_episodes():
    # From frame 2 on: the long episode touches at frames 2 and 3, the short one
    # not at frame 2. Pooled that is 2 of 3 frames; the mean of the by-frame
    # shares (0.5 at frame 2, 1.0 at frame 3) would say 0.75.
    long = np.stack([np.array([-1.0, -1.0, 1.0, 1.0])] + [np.zeros(4)] * 4, axis=1)
    short = np.stack([np.array([-1.0, -1.0, -1.0])] + [np.zeros(3)] * 4, axis=1)
    out = stats.aggregate([(long, "T"), (short, "T")], goal_h=1, envs={"T": StubEnv()}, episodes=2)
    assert out["contact_share_by_frame"] == [0.0, 0.0, 0.5, 1.0]
    assert out["contact_share_from_frame"] == [0.2857, 0.4, 0.6667, 1.0]


def test_segments_stats_reads_a_pool_with_its_seed_and_checksum(tmp_path):
    t = np.arange(4, dtype=np.float64)
    seg = np.stack([t * 0 + 1, t * 0, t, t * 0, t * 0], axis=1)
    pool = tmp_path / "val_T" / "plan_targets.pkl"
    pool.parent.mkdir()
    with open(pool, "wb") as f:
        pickle.dump({"traj_len": 3, "seed": 42, "segments": [{"states": seg, "shape": "T"}]}, f)
    out = stats.segments_stats(pool, {"T": StubEnv()})
    assert out["goal_H"] == 3 and out["seed"] == 42 and out["segments"] == 1
    assert out["inputs"] == {"plan_targets.pkl": hashlib.sha256(pool.read_bytes()).hexdigest()}
    assert "start_frame" not in out and "no_contact_start_frame" not in out


def test_markdown_lists_one_column_per_split():
    column = {
        "episodes": 1,
        "frames": 7,
        "segments": 4,
        "frame_contact_share": 0.5,
        "no_contact_segment_share": 0.25,
        "no_contact_segment_share_without_goal": 0.5,
        "contact_ratio": {"mean": 0.5, "p5": 0.0, "p50": 0.5, "p95": 1.0},
        "block_translation": {"mean": 3.0, "p5": 0.0, "p50": 3.0, "p95": 6.0},
        "block_rotation": {"mean": 0.1, "p5": 0.0, "p50": 0.1, "p95": 0.2},
    }
    text = stats.markdown({"goal_H": 3, "splits": {"train": column, "val": column}})
    assert text.splitlines()[0] == "| | train | val |"
    assert "| segments | 4 of 3 steps | 4 of 3 steps |" in text
    assert "50%" in text and "25.0%" in text and "50.0%" in text

"""scripts/pusht_segment_stats.py: contact geometry and per-segment measures,
on the T block's pieces as the env defines them, with no simulator or data."""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "pusht_segment_stats",
    Path(__file__).resolve().parents[1] / "scripts" / "pusht_segment_stats.py",
)
assert _spec is not None and _spec.loader is not None
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)

# PushTEnv(shape="T").block.shapes after a reset, in body coordinates, and the agent radius
T_PIECES = [
    np.array([(-15.0, 30.0), (15.0, 30.0), (15.0, 120.0), (-15.0, 120.0)]),
    np.array([(-60.0, 0.0), (60.0, 0.0), (60.0, 30.0), (-60.0, 30.0)]),
]
RADIUS = 15.0


def _state(agent_xy, block_xy=(256.0, 256.0), angle=0.0):
    return np.array([*agent_xy, *block_xy, angle], dtype=np.float64)


def test_point_polygon_distance_inside_edge_and_corner():
    square = np.array([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    points = np.array([(5.0, 5.0), (5.0, -3.0), (13.0, 14.0)])
    np.testing.assert_allclose(stats.point_polygon_distance(points, square), [0.0, 3.0, 5.0])


def test_contact_follows_the_block_pose():
    bx, by = 256.0, 256.0
    # Unrotated block: the stem's top edge is 120 px up the body's y axis.
    states = np.stack(
        [
            _state((bx, by + 60.0)),  # inside the stem
            _state((bx, by + 120.0 + RADIUS + 0.5)),  # within the 1 px tolerance of the top edge
            _state((bx, by + 120.0 + RADIUS + 1.5)),  # just beyond it
            _state((bx + 200.0, by)),  # far away
        ]
    )
    np.testing.assert_array_equal(
        stats.contact_mask(states, T_PIECES, RADIUS), [True, True, False, False]
    )
    # Rotated by pi/2 the stem points along -x in world coordinates: an offset
    # along -x is inside it, and one of 100 px along +y clears the crossbar.
    rotated = np.stack(
        [
            _state((bx, by + 100.0), angle=np.pi / 2),
            _state((bx - 60.0, by), angle=np.pi / 2),
        ]
    )
    np.testing.assert_array_equal(stats.contact_mask(rotated, T_PIECES, RADIUS), [False, True])


def test_segment_measures_count_contact_and_block_motion():
    # 6 frames, goal_H=4: starts 0 and 1, goals 4 and 5; contact is counted over
    # the 5 frames from start through goal, so 3 of 5 and 2 of 5; the block
    # moves 3 px per frame along x and turns 0.1 rad per frame.
    t = np.arange(6, dtype=np.float64)
    states = np.stack([t * 0, t * 0, 3.0 * t, t * 0, 0.1 * t], axis=1)
    contact = np.array([True, True, False, False, True, False])
    out = stats.segment_measures(states, contact, goal_h=4)
    np.testing.assert_allclose(out["contact_ratio"], [3 / 5, 2 / 5])
    np.testing.assert_allclose(out["block_translation"], [12.0, 12.0])
    np.testing.assert_allclose(out["block_rotation"], [0.4, 0.4])
    assert all(len(v) == 0 for v in stats.segment_measures(states[:4], contact[:4], 4).values())


def test_rotation_takes_the_shorter_arc():
    states = np.zeros((2, 5))
    states[1, 4] = 2 * np.pi - 0.3
    out = stats.segment_measures(states, np.zeros(2, dtype=bool), goal_h=1)
    np.testing.assert_allclose(out["block_rotation"], [0.3])

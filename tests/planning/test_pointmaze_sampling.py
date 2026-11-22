"""Recorded-pose pair selection: draw order and the per-pair draw budget."""

import random

import numpy as np
import pytest

from jepa_agent.planning.pointmaze_sampling import MAX_DRAWS_PER_PAIR, recorded_pairs


def far_goal_track(n=20000, far_every=1500):
    """x jumps by 10 only at every ``far_every``-th step, so about 0.3% of
    5-frame-offset pairs are at least 6 apart (rarer than Medium hard goals)."""
    x = np.zeros(n)
    x[1:] = np.where(np.arange(1, n) % far_every == 0, 10.0, 0.0)
    states = np.zeros((1, n, 7))
    states[0, :, 0] = np.cumsum(x)
    return states


def research_pairs(states, lengths, *, steps, min_distance, n_evals, rng):
    """The research sampler's loop (per-pair budget of 10,000 draws)."""
    selected, pairs = set(), []
    for _ in range(n_evals):
        for _attempt in range(10_000):
            start = (rng.choice([0]), rng.randint(0, lengths[0] - steps - 1))[1]
            far = np.linalg.norm(states[0, start + steps, :2] - states[0, start, :2])
            if min_distance > 0 and (far < min_distance or (0, start) in selected):
                continue
            break
        selected.add((0, start))
        pairs.append((0, start))
    return pairs


def test_a_rare_filter_needs_more_than_the_old_total_budget_and_matches_research():
    states = far_goal_track()
    got = recorded_pairs(
        states,
        [20000],
        goal_H=25,
        frameskip=5,
        min_goal_distance=6.0,
        n_evals=50,
        rng=random.Random(102),
    )
    want = research_pairs(
        states, [20000], steps=5, min_distance=6.0, n_evals=50, rng=random.Random(102)
    )
    assert got == want and len(got) == 50


def test_an_impossible_filter_still_raises():
    with pytest.raises(ValueError, match="too few recorded goal pairs"):
        recorded_pairs(
            np.zeros((1, 100, 7)),
            [100],
            goal_H=25,
            frameskip=5,
            min_goal_distance=1.0,
            n_evals=2,
            rng=random.Random(0),
        )
    assert MAX_DRAWS_PER_PAIR == 10_000

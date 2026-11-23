"""Renderer- and torch-free recorded-pose selection shared with planning.

Keep the Python RNG call order stable: choice of eligible episode, then offset,
including rejected distance/duplicate draws.
"""

import logging

import numpy as np

#: draws allowed per accepted pair, as in the research sampler (a far-goal filter on a
#: Medium validation trajectory accepts about 1% of draws)
MAX_DRAWS_PER_PAIR = 10_000


def recorded_pairs(states, lengths, *, goal_H, frameskip, min_goal_distance, n_evals, rng):
    if frameskip <= 0 or goal_H <= 0 or goal_H % frameskip:
        raise ValueError("goal_H must be positive and divisible by frameskip")
    if n_evals < 1:
        raise ValueError("n_evals must be positive")
    steps = goal_H // frameskip
    eligible = [i for i in range(len(lengths)) if lengths[i] > steps]
    if not eligible:
        raise ValueError("No trajectory is long enough for the recorded goal offset")
    if not np.isfinite(min_goal_distance) or min_goal_distance < 0:
        raise ValueError("min_goal_distance must be finite and nonnegative")
    pairs: list[tuple[int, int]] = []
    attempts = 0
    selected = set()
    for _ in range(n_evals):
        for _draw in range(MAX_DRAWS_PER_PAIR):
            attempts += 1
            episode = rng.choice(eligible)
            start = rng.randint(0, int(lengths[episode]) - steps - 1)
            initial = np.asarray(states[episode, start])
            goal = np.asarray(states[episode, start + steps])
            if min_goal_distance and (
                np.linalg.norm(goal[:2] - initial[:2]) < min_goal_distance
                or (episode, start) in selected
            ):
                continue
            break
        else:
            break  # no pair passes the filter within the draw budget
        selected.add((episode, start))
        pairs.append((episode, start))
    logging.getLogger(__name__).info(
        "Recorded goals: %d/%d accepted (%.3f), min Euclidean distance %.3f",
        len(pairs),
        attempts,
        len(pairs) / max(attempts, 1),
        min_goal_distance,
    )
    if len(pairs) < n_evals:
        raise ValueError(
            f"too few recorded goal pairs: {len(pairs)}/{n_evals} "
            f"accepted in {attempts} attempts; min_goal_distance={min_goal_distance}"
        )
    return pairs

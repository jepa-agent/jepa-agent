"""Sensor-level visual corruption, applied at the env boundary.

Corruption models a degraded camera, so it lives in a wrapper around any
:class:`~jepa_agent.envs.core.AgentEnv` rather than inside individual envs or
the evaluator: every consumer (planner, evaluator, test-time adaptation, data
collection) sees the corrupted world uniformly. ``make_env`` installs it when
``corruption`` is set.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict


def apply_salt_pepper(frame: np.ndarray, density: float, rng: np.random.RandomState) -> np.ndarray:
    """Salt-and-pepper noise on a single HxWxC uint8 frame."""
    h, w = frame.shape[:2]
    out = frame.copy()
    n = int(density * h * w)
    ys = rng.randint(0, h, n)
    xs = rng.randint(0, w, n)
    out[ys, xs] = 255
    ys = rng.randint(0, h, n)
    xs = rng.randint(0, w, n)
    out[ys, xs] = 0
    return out


def apply_blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with the given sigma."""
    # Deferred: cv2 ships with the envs-pusht extra, but this module is imported
    # by make_env for every env — a maze-only install must not require it.
    import cv2

    k = max(3, int(2 * round(3 * sigma) + 1))
    return cv2.GaussianBlur(frame, (k, k), sigmaX=sigma, sigmaY=sigma)


def apply_dark(frame: np.ndarray, factor: float) -> np.ndarray:
    """Darken by multiplying pixel values by factor < 1."""
    out = frame.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


#: name -> (function, default level)
CORRUPTIONS: dict[str, tuple[Any, float]] = {
    "blur": (apply_blur, 2.0),
    "snp1": (apply_salt_pepper, 0.01),
    "snp5": (apply_salt_pepper, 0.05),
    "dark": (apply_dark, 0.5),
}


def corrupt_frames(
    frames: np.ndarray,
    corruption_name: str | None,
    level: float | None = None,
    seed: int | None = 0,
) -> np.ndarray:
    """Apply a corruption to (..., H, W, C) uint8 frames, preserving shape/dtype.

    ``seed=None`` draws fresh system-entropy noise per call; an int seed is
    reproducible.
    """
    if corruption_name is None or corruption_name == "none":
        return frames

    if corruption_name not in CORRUPTIONS:
        raise ValueError(
            f"Unknown corruption '{corruption_name}'. Choose from: {list(CORRUPTIONS)}"
        )

    func, default_level = CORRUPTIONS[corruption_name]
    if level is None:
        level = default_level

    rng = np.random.RandomState(seed)
    orig_shape = frames.shape
    flat = frames.reshape(-1, *frames.shape[-3:])  # (N, H, W, C)
    out = np.empty_like(flat)
    for i in range(flat.shape[0]):
        if corruption_name.startswith("snp"):
            out[i] = func(flat[i], level, rng)
        else:
            out[i] = func(flat[i], level)
    return out.reshape(orig_shape)


def corrupt_obs_dict(
    obs: Mapping[str, np.ndarray],
    corruption_name: str | None,
    level: float | None = None,
    seed: int | None = 0,
) -> ObsDict:
    """Corrupt the ``visual`` key of an obs dict; other keys are shared."""
    if corruption_name is None or corruption_name == "none":
        return dict(obs)
    out = dict(obs)
    out["visual"] = corrupt_frames(obs["visual"], corruption_name, level, seed)
    return out


class CorruptionWrapper(AgentEnv):
    """Wrap any :class:`AgentEnv` so every visual observation it emits is corrupted.

    Noise is drawn fresh on every call by default (``seed=None``), modeling a
    continuously noisy sensor; pass a seed for reproducible corruption (e.g.
    when preparing goal images). Each frame is rendered and corrupted exactly
    once: the episode prepends its own copy of the acted-on frame, so no frame
    is corrupted twice.
    """

    def __init__(
        self,
        env: AgentEnv,
        corruption: str,
        level: float | None = None,
        seed: int | None = None,
    ) -> None:
        if corruption not in CORRUPTIONS:
            raise ValueError(f"Unknown corruption '{corruption}'. Choose from: {list(CORRUPTIONS)}")
        self.env = env
        self.corruption = corruption
        self.level = level
        self.seed = seed

    def _corrupt(self, obs: Mapping[str, np.ndarray]) -> ObsDict:
        return corrupt_obs_dict(obs, self.corruption, self.level, self.seed)

    def reset(self, seed: int, state: np.ndarray, **params: Any) -> tuple[ObsDict, np.ndarray]:
        obs, state_0 = self.env.reset(seed, state, **params)
        return self._corrupt(obs), state_0

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = self.env.step(actions)
        return self._corrupt(obses), states

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        return self.env.evaluate(state, task)

    def measure(self, state: np.ndarray, task: Any) -> dict[str, np.ndarray]:
        return self.env.measure(state, task)

    def sample_random_start_state(self, seed: int, **knobs: Any) -> np.ndarray:
        return self.env.sample_random_start_state(seed, **knobs)

    def sample_random_goal_state(
        self, seed: int, start_state: np.ndarray, **knobs: Any
    ) -> np.ndarray:
        return self.env.sample_random_goal_state(seed, start_state, **knobs)

    def close(self) -> None:
        self.env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

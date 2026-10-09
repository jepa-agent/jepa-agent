"""Drive statistics and collector metadata without torch, rendering or physics."""

import importlib.util
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def collector():
    spec = importlib.util.spec_from_file_location(
        "collect_pointmaze", Path(__file__).resolve().parents[2] / "scripts/collect_pointmaze.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_drive_statistics(seed):
    module = collector()
    actions = np.array(list(islice(module.drive_actions(np.random.RandomState(seed)), 30000)))
    assert np.all(np.abs(actions) <= 1)
    assert actions[:, 0].mean() > 0.1
    assert np.count_nonzero(actions[:, 0] < 0) > 100
    assert np.count_nonzero(np.diff(np.sign(actions[:, 0]))) > 10
    assert np.corrcoef(actions[:-1, 1], actions[1:, 1])[0, 1] > 0.9
    blocks = actions.reshape(-1, 5, 2)
    # Clipping can hold one coordinate at a bound briefly.
    assert np.all(np.any(np.diff(blocks, axis=1) != 0, axis=(1, 2)))
    assert pytest.approx(0.85) == module.DRIVE_TURN_SMOOTH**5
    assert pytest.approx(0.8**2 * 0.23**2 / (1 - 0.85**2)) == module.DRIVE_TURN_NOISE**2 / (
        1 - module.DRIVE_TURN_SMOOTH**2
    )
    restricted = np.array(
        list(islice(module.drive_actions(np.random.RandomState(seed), turn_max=0.1), 1000))
    )
    assert np.all(np.abs(restricted[:, 1]) <= 0.1)


@pytest.mark.parametrize("action_mode,exploration", [("world", "iid"), ("unicycle", "drive")])
def test_manifest_and_packed_actions(tmp_path, monkeypatch, action_mode, exploration):
    import sys

    saved = {}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            from_numpy=lambda x: x,
            tensor=lambda x, **kw: x,
            int64=np.int64,
            save=lambda x, p: saved.update({p.name: x}),
        ),
    )

    class FakeEnv:
        frame_skip = 5
        n_landmarks = 4
        heading_alpha = 0.2

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.env = self

        def sample_random_start_state(self, seed):
            return np.zeros(7)

        def _render_frame(self):
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def reset(self, seed, initial):
            return {"visual": self._render_frame()}, initial

        def step(self, action):
            return {}, 0, False, {"state": np.zeros(7)}

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "jepa_agent.envs.pointmaze.wrapper",
        SimpleNamespace(PointMazeAgentEnv=FakeEnv),
    )
    module = collector()
    path = tmp_path / "data"
    module.collect(
        path,
        action_mode=action_mode,
        exploration=exploration,
        frames=3,
        render_size=2,
    )
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["action_low"] == [-1, -1]
    assert manifest["action_high"] == [1, 1]
    if exploration == "drive":
        assert manifest["drive"] == dict(
            reversal_rate=0.01,
            thrust_mean=0.6,
            thrust_smooth=0.95,
            thrust_noise=module.DRIVE_THRUST_NOISE,
            turn_smooth=module.DRIVE_TURN_SMOOTH,
            turn_noise=module.DRIVE_TURN_NOISE,
            turn_max=1.0,
            innovation_df=2.0,
        )
        expected = np.array(list(islice(module.drive_actions(np.random.RandomState(0)), 15)))
        np.testing.assert_allclose(saved["actions.pth"].reshape(-1, 2), expected)
    else:
        assert manifest["drive"] is None


@pytest.mark.parametrize("seed", [0, 7])
def test_drive_heavy_tails_reach_bounds_without_piling_up(seed):
    module = collector()
    actions = np.array(list(islice(module.drive_actions(np.random.RandomState(seed)), 50000)))
    turn = actions[:, 1]
    assert np.all(np.abs(actions) <= 1)
    assert np.mean(np.abs(turn) > 0.8) > 0.01  # heavy tails cover large turns
    assert np.mean(np.abs(actions) >= 0.999) < 0.005  # reflection: no mass at the bounds
    blocks = actions.reshape(-1, 5, 2)
    assert np.mean((blocks.max(axis=1) - blocks.min(axis=1)).max(axis=1) > 0.5) > 0.05


def test_reflect():
    module = collector()
    assert module._reflect(0.3, 1.0) == pytest.approx(0.3)
    assert module._reflect(1.2, 1.0) == pytest.approx(0.8)
    assert module._reflect(-1.5, 1.0) == pytest.approx(-0.5)
    assert module._reflect(3.5, 1.0) == pytest.approx(-0.5)
    assert module._reflect(0.7, 0.5) == pytest.approx(0.3)

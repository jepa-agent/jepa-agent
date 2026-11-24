"""Pure geometry and randomized reflex tests, without torch or MuJoCo."""

from types import SimpleNamespace

import numpy as np

from jepa_agent.envs.pointmaze.driving import ReflexConfig, ReflexDrive, reflect
from jepa_agent.envs.pointmaze.geometry import MazeGeometry


def test_reflect():
    np.testing.assert_allclose(reflect(np.array([-1.5, 1.2]), -1, 1), [-0.5, 0.8])
    np.testing.assert_allclose(reflect(-0.2, 0, 1), 0.2)


def test_rays_and_junction_randomness():
    walls = np.ones((9, 9), bool)
    walls[1:-1, 1:-1] = False
    geometry = MazeGeometry(walls, scale=2, radius=0.25)
    env = SimpleNamespace(
        geometry=geometry,
        heading=0,
        max_turn=np.pi / 20,
        data=SimpleNamespace(qpos=np.array([7.6, 7.6]), qvel=np.zeros(2)),
    )
    np.testing.assert_array_equal(geometry.rays(env.data.qpos, 0), np.full(9, 4.0))
    targets = []
    for seed in range(20):
        policy = ReflexDrive(
            np.random.RandomState(seed),
            ReflexConfig(burst_probability=0, stop_probability=0, turn_probability=0),
        )
        actions = []
        for _ in range(50):
            actions.append(policy.action(env))
        targets.append(policy.target)
        assert np.all(np.array(actions) >= [0, -1])
        assert np.all(np.array(actions) <= [1, 1])
    assert len(set(targets)) >= 5


def test_obstacle_changes_next_raw_action():
    walls = np.ones((5, 5), bool)
    walls[1:4, 1:4] = False
    env = SimpleNamespace(
        geometry=MazeGeometry(walls, scale=2, radius=0.25),
        heading=0,
        max_turn=np.pi / 20,
        data=SimpleNamespace(qpos=np.array([3.6, 3.6]), qvel=np.zeros(2)),
    )
    config = ReflexConfig(
        burst_probability=0,
        stop_probability=0,
        turn_probability=0,
        thrust_noise=0,
        turn_noise=0,
    )
    policy = ReflexDrive(np.random.RandomState(1), config)
    policy.hold, policy.target = 30, 0
    first = policy.action(env)
    env.data.qpos[:] = [6.34, 3.6]
    second = policy.action(env)
    assert first[0] == 0.6 and second[0] < 0.2


def test_drive_reflected_bounds_smoothness_and_manifest():
    from jepa_agent.envs.pointmaze.driving import Drive, DriveConfig

    config = DriveConfig()
    policy = Drive(np.random.RandomState(0), config)
    actions = np.array([policy.action() for _ in range(20000)])
    assert np.all(actions > [-1, -1]) and np.all(actions < [1, 1])
    assert np.corrcoef(actions[:-1, 1], actions[1:, 1])[0, 1] > 0.9
    for i, (low, high) in enumerate(((-1, 1), (-1, 1))):
        assert np.mean((actions[:, i] < low + 1e-4) | (actions[:, i] > high - 1e-4)) < 0.001
    manifest = config.manifest()
    assert manifest == {
        "forward_only": False,
        "reversal_rate": 0.01,
        "thrust_mean": 0.6,
        "thrust_ar": 0.95,
        "thrust_noise": 0.12,
        "turn_ar": 0.85 ** (1 / 5),
        "turn_noise": 0.0876,
        "innovation_df": 2.0,
        "initial_action": [0.6, 0.0],
        "action_low": [-1.0, -1.0],
        "action_high": [1.0, 1.0],
        "bounds_method": "reflection",
        "cadence": "every raw env.step",
        "state_independent": True,
    }


def test_drive_never_reads_state():
    from jepa_agent.envs.pointmaze.driving import Drive

    class Unreadable:
        def __getattribute__(self, name):
            raise AssertionError("drive read environment state")

    first, second = Drive(np.random.RandomState(1)), Drive(np.random.RandomState(1))
    for _ in range(100):
        np.testing.assert_array_equal(first.action(), second.action(Unreadable()))


def test_reversal_direction_statistics():
    from jepa_agent.envs.pointmaze.driving import Drive, DriveConfig

    policy = Drive(np.random.RandomState(7))
    counts, switches = {1: 0, -1: 0}, {1: 0, -1: 0}
    negative = 0
    for _ in range(100000):
        previous = policy.direction
        counts[previous] += 1
        negative += policy.action()[0] < 0
        switches[previous] += policy.direction != previous
    assert abs(switches[1] / counts[1] - 0.01) < 0.002
    assert abs(switches[-1] / counts[-1] - 0.04) < 0.005
    assert 0.77 < counts[1] / 100000 < 0.83
    assert negative > 10000
    forward = Drive(np.random.RandomState(7), DriveConfig(forward_only=True))
    assert all(forward.action()[0] >= 0 for _ in range(10000))
    assert forward.direction == 1


def test_escape_stationary_clearance_release_and_cap():
    from jepa_agent.envs.pointmaze.driving import Escape

    rays = np.zeros(9)
    env = SimpleNamespace(
        geometry=SimpleNamespace(rays=lambda *args: rays),
        heading=0,
        data=SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2)),
    )
    sampled = np.array([0.6, 0.2])
    for forward_only in (False, True):
        escape = Escape(np.random.RandomState(1), forward_only)
        for _ in range(11):
            action = escape.action(env, sampled)
        assert escape.active
        assert action[0] == (0 if forward_only else -0.5)
        assert 5 <= escape.back_steps <= 10
        # Moving backwards is not a release condition.
        env.data.qvel[:] = [-1, 0]
        escape.action(env, sampled)
        assert escape.active
        env.data.qvel[:] = 0
        # Old speed-based logic would spin forever at zero speed here.
        rays[4] = 1.01
        if not forward_only:
            while escape.age < escape.back_steps:
                assert escape.action(env, sampled)[0] == -0.5
        np.testing.assert_array_equal(escape.action(env, sampled), sampled)
        assert not escape.active and escape.clearance_exits == 1
        rays[4] = 0
        previous_steps = escape.steps_active
        for _ in range(60):
            escape.action(env, sampled)
        assert escape.cap_exits == 1
        assert escape.steps_active - previous_steps == 41


def test_mixture_segments_and_weighted_shares(monkeypatch):
    from jepa_agent.envs.pointmaze.driving import Mixture, MixtureConfig

    for share in (0, 0.25, 0.5, 1):
        policy = Mixture(np.random.RandomState(11), MixtureConfig(drive_share=share))
        for sampler in policy.policies.values():
            monkeypatch.setattr(sampler, "action", lambda env: np.zeros(2))
        lengths, drive_steps = [], 0
        for _ in range(100000):
            if policy.remaining == 0:
                policy.action(None)
                lengths.append(policy.remaining + 1)
            else:
                policy.action(None)
            drive_steps += policy.label == "drive"
        assert min(lengths) == 50 and max(lengths) == 200
        assert abs(np.mean(lengths) - 125) < 5
        assert abs(drive_steps / 100000 - share) < 0.06

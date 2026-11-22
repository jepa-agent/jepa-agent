"""CPU-only baseline tests; simulator tests never allocate a renderer."""

import json
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from jepa_agent.evaluation.pointmaze_baselines import (
    build_env,
    evaluate,
    load_tasks,
    main,
    regenerate_tasks,
    rollout,
    step_budget,
    trajectory_metrics,
)


def config():
    return dict(
        env=dict(name="point_maze", kwargs=dict(view="egocentric", maze_scale=2.0)),
        seed=100,
        frameskip=5,
        goal_H=10,
        min_goal_distance=1.0,
        n_evals=8,
        agent=dict(n_taken_env_steps=5),
        planner=dict(horizon_env_steps=10),
        max_replans=2,
        task_source="pointmaze_recorded",
    )


def recorded_data():
    states = np.zeros((4, 12, 7), dtype=np.float32)
    states[:, :, 0] = np.array([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    states[:, :, 1] = np.arange(4)[:, None]
    states[:, :, 4] = np.arange(12) / 10
    return states, np.array([2, 8, 12, 5])


@pytest.mark.parametrize("minimum", [0, 1.0])
def test_regeneration_preserves_original_planner_rng(minimum):
    cfg = config()
    cfg["min_goal_distance"] = minimum
    states, lengths = recorded_data()
    # Independent reference to the planner's pre-extraction algorithm.
    rng = random.Random(cfg["seed"])
    selected = set()
    pairs: list[tuple[int, int]] = []
    steps = cfg["goal_H"] // cfg["frameskip"]
    eligible = [i for i in range(len(lengths)) if lengths[i] > steps]
    while len(pairs) < cfg["n_evals"]:
        e = rng.choice(eligible)
        s = rng.randint(0, int(lengths[e]) - steps - 1)
        if np.linalg.norm(states[e, s + steps, :2] - states[e, s, :2]) < minimum:
            continue
        if minimum and (e, s) in selected:
            continue
        selected.add((e, s))
        pairs.append((e, s))
    starts, goals, _ = regenerate_tasks(states, lengths, cfg)
    np.testing.assert_array_equal(starts, [states[e, s] for e, s in pairs])
    np.testing.assert_array_equal(goals, [states[e, s + steps] for e, s in pairs])


def test_regeneration_matches_planner_entrypoint(tmp_path):
    torch = pytest.importorskip("torch")
    from jepa_agent.planning.tasks import from_pointmaze_recorded

    cfg = config()
    states, lengths = recorded_data()
    dset = SimpleNamespace(
        states=torch.from_numpy(states),
        actions=torch.zeros(4, 12, 10),
        stored_frameskip=5,
        get_seq_length=lambda i: lengths[i],
    )

    class Dataset:
        def __len__(self):
            return len(lengths)

        def __getattr__(self, key):
            return getattr(dset, key)

    ctx: Any = SimpleNamespace(
        dset=Dataset(),
        env_name="point_maze",
        frameskip=5,
        goal_H=10,
        min_goal_distance=1.0,
        n_evals=8,
        eval_seed=[100 * i + 1 for i in range(8)],
        env=SimpleNamespace(reset=lambda seeds, goals, params: ({"proprio": goals}, goals)),
    )
    previous = random.getstate()
    try:
        random.seed(cfg["seed"])
        spec = from_pointmaze_recorded(ctx)
    finally:
        random.setstate(previous)
    spec.save(tmp_path / "task_spec.npz")
    saved = load_tasks(tmp_path / "task_spec.npz", "point_maze")
    regenerated = regenerate_tasks(states, lengths, cfg)
    for a, b in zip(saved[:2], regenerated[:2], strict=True):
        np.testing.assert_array_equal(a, b)
    assert saved[2] == regenerated[2]


def test_metrics():
    states = np.zeros((4, 7))
    states[:, 0] = [2, 0.5, 0.25, 2]
    states[:, 4] = [0, np.pi, 2 * np.pi, 0]
    metrics = trajectory_metrics(states, np.zeros(7), [True, False, True], 1.0)
    assert metrics == dict(
        anytime_success=True,
        anytime_strict_0_5_success=True,
        final_success=False,
        anytime_pose_success_30deg=True,
        final_pose_success_30deg=False,
        first_success_step=1,
        path_length=3.5,
        wall_contact_share=2 / 3,
    )
    assert trajectory_metrics(states[:2], np.zeros(7), [False], 0.5)["first_success_step"] is None
    states[:, 0] = 0
    assert trajectory_metrics(states, np.zeros(7), [False] * 3, 1)["first_success_step"] == 0
    states[-1, 4] = np.pi / 6
    assert trajectory_metrics(states, np.zeros(7), [False] * 3, 1)["final_pose_success_30deg"]


def test_budget():
    cfg = config()
    assert step_budget(cfg, 10) == 10
    cfg["agent"]["n_taken_env_steps"] = None
    assert step_budget(cfg, 10) == 20
    cfg["planner"]["horizon_env_steps"] = None
    assert step_budget(cfg, 15) == 30
    cfg["agent"]["n_taken_env_steps"] = 3
    with pytest.raises(ValueError, match="divisible"):
        step_budget(cfg, 10)


@pytest.fixture
def physics_env(monkeypatch):
    pytest.importorskip("mujoco")
    from jepa_agent.envs.pointmaze.env import PointMazeEnv

    def forbidden(*args, **kwargs):
        pytest.fail("physics baseline attempted to create a renderer")

    monkeypatch.setattr(PointMazeEnv, "_ensure_renderer", forbidden)
    monkeypatch.setattr(PointMazeEnv, "prepare_for_render", forbidden)
    env = build_env(config())
    yield env
    env.close()


@pytest.mark.parametrize("policy", ["random", "reflex"])
def test_bounds_and_goal_blindness(physics_env, policy):
    env = physics_env
    start = np.array([1.6, 1.6, 0, 0, 0, 1, 0])
    env.set_target([1.6, 2])
    a = rollout(env, start, policy=policy, policy_seed=7, env_seed=1, budget=100)
    env.set_target([5.6, 5.6])
    b = rollout(env, start, policy=policy, policy_seed=7, env_seed=1, budget=100)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert np.all(a[1] >= env.action_low)
    assert np.all(a[1] <= env.action_high)
    assert len(a[0]) == 101


def test_cli_and_summary(physics_env, tmp_path):
    cfg = config()
    from omegaconf import OmegaConf

    OmegaConf.save(cfg, tmp_path / "resolved_config.yaml")
    start = np.array([[1.6, 1.6, 0, 0, 0, 1, 0]])
    meta = dict(env_name="point_maze", goal_H=10, params=[{}])
    np.savez(tmp_path / "task_spec.npz", meta=json.dumps(meta), state_0=start, state_g=start)
    main(["--run", str(tmp_path), "--output", str(tmp_path / "report.json"), "--per-task"])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["budget_env_steps"] == 10
    for result in report["results"].values():
        assert result["n_tasks"] == 1
        assert result["n_episodes"] == 3
        assert len(result["per_seed"]) == 3
        assert result["means"]["anytime_success"] == 1
        assert result["means"]["first_success_step"] == 0
    # Evaluation goals change scores but cannot change the recorded trajectories.
    for suffix, goal in [("a", start), ("b", start + np.array([10, 10, 0, 0, 0, 0, 0]))]:
        evaluate(physics_env, start, goal, cfg, 10, [0], rollout_dir=tmp_path / suffix)
    for policy in ("reflex", "random"):
        with (
            np.load(tmp_path / "a" / f"{policy}_seed0_task0.npz") as a,
            np.load(tmp_path / "b" / f"{policy}_seed0_task0.npz") as b,
        ):
            np.testing.assert_array_equal(a["states"], b["states"])
            np.testing.assert_array_equal(a["exec_actions"], b["exec_actions"])

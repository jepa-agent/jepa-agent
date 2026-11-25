import pickle
import random
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.base import ObsGoal, TextGoal  # noqa: E402
from jepa_agent.data.envs.pusht import make_pusht_stats_stub  # noqa: E402
from jepa_agent.data.traj_dataset import TrajSubset  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.tasks import (  # noqa: E402
    TaskContext,
    TaskSpec,
    prepare_task_spec,
)

N_EVALS = 3
GOAL_H = 4
FRAMESKIP = 2


@pytest.fixture
def env():
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS)])
    yield env
    env.close()


def make_ctx(env, **overrides):
    kwargs = {
        "dset": ph.DummyDset(),
        "env": env,
        "env_name": "dummy",
        "preprocessor": ph.make_preprocessor(),
        "eval_seed": [1, 2, 3],
        "n_evals": N_EVALS,
        "goal_H": GOAL_H,
        "frameskip": FRAMESKIP,
        "seed": 7,
    }
    kwargs.update(overrides)
    return TaskContext(**kwargs)


def goal_obs(spec: TaskSpec) -> dict[str, np.ndarray]:
    assert isinstance(spec.goal, ObsGoal)
    return spec.goal.obs


def state_g(spec: TaskSpec) -> np.ndarray:
    assert spec.state_g is not None
    return spec.state_g


def assert_reachability(targets):
    """state_g must equal state_0 plus the (identity-normalized) action sum."""
    assert targets.gt_actions is not None
    total = targets.gt_actions.reshape(targets.gt_actions.shape[0], -1, 2).sum(dim=1)
    expected = torch.tensor(targets.state_0, dtype=torch.float32) + total
    assert torch.allclose(torch.tensor(state_g(targets), dtype=torch.float32), expected, atol=1e-5)


def test_from_dset_shapes_and_replay(env):
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    assert targets.env_name == "dummy"
    assert goal_obs(targets)["visual"].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    assert goal_obs(targets)["proprio"].shape == (N_EVALS, 1, 2)
    assert targets.gt_actions is not None
    assert targets.gt_actions.shape == (N_EVALS, GOAL_H // FRAMESKIP, FRAMESKIP * 2)
    assert targets.goal_H == GOAL_H
    assert_reachability(targets)
    # goal obs is the endpoint of the env replay
    assert np.allclose(goal_obs(targets)["proprio"][:, 0], state_g(targets), atol=1e-5)
    # the dataset's per-trajectory params reached every member env's reset, and ride on the targets
    for member in env.envs:
        assert member.reset_params and "shape" in member.reset_params[-1]
    assert len(targets.params) == N_EVALS and all("shape" in p for p in targets.params)


def _segment_distances(dset, goal_h):
    """Straight-line start-to-goal distance of every goal_h-step segment of the dummy set."""
    dists = []
    for i in range(len(dset)):
        _obs, _act, state, _params = dset[i]
        for offset in range(state.shape[0] - goal_h):
            dists.append(float(torch.linalg.vector_norm(state[offset + goal_h] - state[offset])))
    return np.array(dists)


def test_from_dset_without_filters_never_asks_the_env(env):
    for member in env.envs:
        member.evaluate = lambda state, task: (_ for _ in ()).throw(AssertionError("asked"))
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    assert targets.state_0.shape == (N_EVALS, ph.STATE_DIM)


# Each segment is drawn once, and only a few percent of the dummy segments pass
# a filter (most start within SUCCESS_DIST of their goal, already a success), so
# the filter tests need more trajectories than the default four.
FILTER_TRAJS = 64


def test_from_dset_min_start_measure_asks_the_env(env):
    dset = ph.DummyDset(n_traj=FILTER_TRAJS)
    dists = _segment_distances(dset, GOAL_H)
    threshold = float(np.median(dists[dists >= ph.SUCCESS_DIST]))
    random.seed(0)
    ctx = make_ctx(env, dset=dset, min_start_measures={"goal_distance": threshold})
    targets = prepare_task_spec("dset", ctx)
    distance = env.measure(targets.state_0, state_g(targets))["goal_distance"]
    assert np.all(distance >= threshold - 1e-6)
    assert not env.evaluate(targets.state_0, state_g(targets))["success"].any()
    assert_reachability(targets)
    # before measuring, each member was reset to the candidate's own dataset params
    resets = [p for m in env.envs for p in m.reset_params if p]
    assert resets and all(str(p["shape"]).startswith("shape_") for p in resets)

    # A filter also rejects starts the env already calls successful.
    for member in env.envs:
        member.evaluate = lambda state, task: ph.EvalResult(success=True, metrics={})
    random.seed(0)
    with pytest.raises(ValueError, match="passing the filters"):
        prepare_task_spec("dset", make_ctx(env, min_start_measures={"goal_distance": 1e-6}))
    for member in env.envs:
        del member.evaluate

    random.seed(0)
    with pytest.raises(ValueError, match="relax them"):
        prepare_task_spec("dset", make_ctx(env, min_start_measures={"goal_distance": 1e6}))

    # An env without measures fails loudly instead of guessing.
    for member in env.envs:
        member.measure = lambda state, task, m=member: ph.AgentEnv.measure(m, state, task)
    with pytest.raises(NotImplementedError, match="has no measures"):
        prepare_task_spec("dset", make_ctx(env, min_start_measures={"goal_distance": threshold}))


def test_from_dset_min_mean_measure_averages_over_the_segment(env):
    dset = ph.DummyDset(n_traj=FILTER_TRAJS)
    dists = _segment_distances(dset, GOAL_H)
    threshold = float(np.percentile(dists, 25))  # a bar many but not all segments clear
    random.seed(0)
    ctx = make_ctx(env, dset=dset, min_mean_measures={"goal_distance": threshold})
    targets = prepare_task_spec("dset", ctx)
    # the dummy env is a point mass: the segment's frames are the start plus the
    # cumulative actions, and its goal is the last of them
    assert targets.gt_actions is not None
    actions = targets.gt_actions.reshape(N_EVALS, -1, ph.STATE_DIM).numpy()
    cumulative = np.concatenate(
        [np.zeros((N_EVALS, 1, ph.STATE_DIM)), np.cumsum(actions, axis=1)], axis=1
    )
    frames = targets.state_0[:, None] + cumulative  # (N, GOAL_H + 1, S)
    distance = np.linalg.norm(frames - state_g(targets)[:, None], axis=-1)
    assert np.all(distance.mean(axis=1) >= threshold - 1e-6)
    assert_reachability(targets)


def test_unknown_measure_fails_loudly(env):
    random.seed(0)
    with pytest.raises(ValueError, match="no measure 'contact'"):
        prepare_task_spec("dset", make_ctx(env, min_start_measures={"contact": 0.1}))


def test_vector_measure_stacks_members(env):
    states = np.zeros((N_EVALS, 3, ph.STATE_DIM))
    tasks = np.ones((N_EVALS, ph.STATE_DIM))
    out = env.measure(states, tasks)
    assert list(out) == ["goal_distance"]
    assert out["goal_distance"].shape == (N_EVALS, 3)
    assert np.allclose(out["goal_distance"], np.sqrt(ph.STATE_DIM))


def test_measure_is_opt_in(env):
    """An env without measures fails loudly instead of guessing."""
    member = env.envs[0]
    with pytest.raises(NotImplementedError, match="has no measures"):
        ph.AgentEnv.measure(member, np.zeros(ph.STATE_DIM), np.ones(ph.STATE_DIM))


def test_from_dset_draws_are_pinned(env):
    """``random.seed(0)`` gives these draws (recorded when segments were drawn
    without replacement), not merely the same draws twice. The three segments
    are distinct; two come from trajectory shape_2 at different offsets."""
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    np.testing.assert_allclose(
        targets.state_0,
        [[0.153457, 0.241708], [0.163975, 0.139172], [0.159532, 0.389557]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        state_g(targets),
        [[0.179486, -0.033409], [0.090787, -0.040626], [-0.103819, 0.507501]],
        atol=1e-6,
    )
    assert targets.params == [
        {"shape": "shape_2", "wall_location": 32},
        {"shape": "shape_2", "wall_location": 32},
        {"shape": "shape_0", "wall_location": 30},
    ]


def test_from_dset_needs_as_many_segments_as_tasks(env):
    """Without replacement, more tasks than segments fails instead of repeating one."""
    random.seed(0)
    one_trajectory = ph.DummyDset(n_traj=1, traj_len=GOAL_H + 2)  # two segments
    with pytest.raises(ValueError, match="dataset's 2 segments ran out"):
        prepare_task_spec("dset", make_ctx(env, dset=one_trajectory))


def test_from_random_action_differs_from_dset(env):
    random.seed(0)
    dset_targets = prepare_task_spec("dset", make_ctx(env))
    random.seed(0)
    rand_targets = prepare_task_spec("random_action", make_ctx(env))
    assert np.array_equal(dset_targets.state_0, rand_targets.state_0)
    assert not torch.equal(dset_targets.gt_actions, rand_targets.gt_actions)
    assert_reachability(rand_targets)


def test_from_random_state(env):
    random.seed(0)
    ctx = make_ctx(env)
    targets = prepare_task_spec("random_state", ctx)
    assert targets.gt_actions is None
    assert goal_obs(targets)["visual"].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    # every sampler call saw its episode's params (the two-room wall must be the episode's)
    for member in env.envs:
        assert member.sampler_knobs and all("shape" in knobs for knobs in member.sampler_knobs)
    # states come from each member env's seeded samplers
    single = ph.DummyAgentEnv()
    for i, seed in enumerate(ctx.eval_seed):
        init = single.sample_random_start_state(seed)
        goal = single.sample_random_goal_state(seed, init)
        assert np.allclose(targets.state_0[i], init)
        assert np.allclose(state_g(targets)[i], goal)


def test_from_file_round_trip(env, tmp_path):
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    path = tmp_path / "task_spec.npz"
    targets.save(path)

    loaded = prepare_task_spec("file", make_ctx(env, task_spec_path=str(path)))
    assert loaded.env_name == "dummy"
    assert np.array_equal(loaded.state_0, targets.state_0)
    assert np.array_equal(state_g(loaded), state_g(targets))
    assert set(goal_obs(loaded)) == set(goal_obs(targets))
    assert np.array_equal(goal_obs(loaded)["visual"], goal_obs(targets)["visual"])
    assert torch.equal(loaded.gt_actions, targets.gt_actions)
    assert loaded.goal_H == targets.goal_H
    assert loaded.params == targets.params


def test_from_file_takes_the_runs_goal_h(env, tmp_path):
    """One task file serves every horizon: the run's goal_H replaces the file's."""
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    path = tmp_path / "task_spec.npz"
    targets.save(path)
    loaded = prepare_task_spec("file", make_ctx(env, task_spec_path=str(path), goal_H=GOAL_H + 5))
    assert loaded.goal_H == GOAL_H + 5
    assert np.array_equal(loaded.state_0, targets.state_0)


def test_from_random_state_ignores_the_segment_filters(env):
    """The filters belong to dset and random_action. random_state's two-frame
    segment only lends its params, so even an impossible floor changes nothing
    and the env is never asked for a measure."""
    random.seed(0)
    plain = prepare_task_spec("random_state", make_ctx(env))
    for member in env.envs:
        member.measure = lambda state, task: (_ for _ in ()).throw(AssertionError("asked"))
    random.seed(0)
    impossible = {"goal_distance": 1e6}
    ctx = make_ctx(env, min_start_measures=impossible, min_mean_measures=impossible)
    filtered = prepare_task_spec("random_state", ctx)
    assert np.array_equal(plain.state_0, filtered.state_0)
    assert np.array_equal(state_g(plain), state_g(filtered))
    assert plain.params == filtered.params


def test_saved_spec_has_no_pickled_objects(env, tmp_path):
    random.seed(0)
    targets = prepare_task_spec("random_state", make_ctx(env))  # gt_actions is None
    path = tmp_path / "task_spec.npz"
    targets.save(path)
    with np.load(path, allow_pickle=False) as data:  # would raise on an object array
        assert "gt_actions" not in data.files
    assert TaskSpec.load(path, "dummy").gt_actions is None


def test_load_refuses_another_envs_spec(env, tmp_path):
    random.seed(0)
    path = tmp_path / "task_spec.npz"
    prepare_task_spec("dset", make_ctx(env)).save(path)
    with pytest.raises(ValueError, match="'dummy', not 'pusht'"):
        TaskSpec.load(path, "pusht")
    with pytest.raises(ValueError, match="not 'pusht'"):
        prepare_task_spec("file", make_ctx(env, env_name="pusht", task_spec_path=str(path)))


def test_len_and_row_counts_are_checked(env):
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    assert len(targets) == N_EVALS
    assert targets.gt_actions is not None
    with pytest.raises(ValueError, match="params"):
        replace(targets, params=targets.params[:-1])
    with pytest.raises(ValueError, match="state_g"):
        replace(targets, state_g=state_g(targets)[:-1])
    with pytest.raises(ValueError, match=r"goal\.visual"):
        replace(targets, goal=ObsGoal({"visual": goal_obs(targets)["visual"][:-1]}))
    with pytest.raises(ValueError, match="gt_actions"):
        replace(targets, gt_actions=targets.gt_actions[:-1])


def test_batch_must_match_n_evals_seeds_and_envs(env):
    with pytest.raises(ValueError, match="must match"):
        prepare_task_spec("dset", make_ctx(env, n_evals=N_EVALS - 1, eval_seed=[1, 2]))


def test_loaded_spec_must_match_n_evals(env, tmp_path):
    random.seed(0)
    path = tmp_path / "task_spec.npz"
    prepare_task_spec("dset", make_ctx(env)).save(path)  # N_EVALS tasks
    small_env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS - 1)])
    ctx = make_ctx(small_env, n_evals=N_EVALS - 1, eval_seed=[1, 2], task_spec_path=str(path))
    with pytest.raises(ValueError, match=f"gave {N_EVALS} tasks; n_evals={N_EVALS - 1}"):
        prepare_task_spec("file", ctx)
    small_env.close()


def test_text_goal_without_goal_state_round_trips(tmp_path):
    spec = TaskSpec(
        env_name="dummy",
        state_0=np.zeros((N_EVALS, 2)),
        params=[{} for _ in range(N_EVALS)],
        state_g=None,  # the env judges by itself
        goal=TextGoal("push the block onto the target"),
        goal_H=GOAL_H,
        gt_actions=None,
    )
    path = tmp_path / "task_spec.npz"
    spec.save(path)
    loaded = TaskSpec.load(path, "dummy")
    assert len(loaded) == N_EVALS and loaded.state_g is None
    assert loaded.goal == TextGoal("push the block onto the target")


def test_no_goal_round_trips(tmp_path):
    """An agent that needs no target: the record holds ``goal=None`` and says so on disk."""
    spec = TaskSpec(
        env_name="dummy",
        state_0=np.zeros((N_EVALS, 2)),
        params=[{} for _ in range(N_EVALS)],
        state_g=np.ones((N_EVALS, 2)),
        goal=None,
        goal_H=GOAL_H,
        gt_actions=None,
    )
    path = tmp_path / "task_spec.npz"
    spec.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert not any(key.startswith("goal") for key in data.files)
    loaded = TaskSpec.load(path, "dummy")
    assert loaded.goal is None and len(loaded) == N_EVALS


def test_params_become_plain_values(env, tmp_path):
    """Regression: the two-room loader hands out 0-d torch tensors for wall and
    door; saving a spec once raised TypeError inside json.dumps. Params are
    normalized at construction, so they save, load, and compare as plain values."""
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    assert all(isinstance(p["wall_location"], int) for p in targets.params)
    spec = TaskSpec(
        env_name="dummy",
        state_0=np.zeros((2, 2)),
        params=[
            {"wall_location": torch.tensor(32), "door_location": np.int64(30), "shape": "T"},
            {"wall_location": torch.tensor(45), "door_location": np.int64(12), "scale": 1.5},
        ],
        state_g=None,
        goal=TextGoal("cross the wall"),
        goal_H=GOAL_H,
        gt_actions=None,
    )
    assert spec.params[0] == {"wall_location": 32, "door_location": 30, "shape": "T"}
    path = tmp_path / "task_spec.npz"
    spec.save(path)
    assert TaskSpec.load(path, "dummy").params == spec.params
    with pytest.raises(TypeError, match="param 'shape'"):
        replace(spec, params=[{"shape": object()}, {}])


def test_tworoom_loader_params_save(tmp_path):
    """Regression at the loader boundary: a real TwoRoomDataset through the dset
    source, saved and reloaded (the bot's finding, twice)."""
    from jepa_agent.data.envs.tworoom import TwoRoomDataset
    from jepa_agent.data.lerobot import convert_frames

    n_traj, traj_len = 4, GOAL_H + 2
    g = torch.Generator().manual_seed(0)
    src = tmp_path / "src"
    (src / "obses").mkdir(parents=True)
    actions = torch.rand(n_traj, traj_len, 2, generator=g) - 0.5
    torch.save(torch.cumsum(actions, dim=1) + 30, src / "states.pth")
    torch.save(actions, src / "actions.pth")
    torch.save(torch.full((n_traj, traj_len), 30), src / "door_locations.pth")
    torch.save(torch.full((n_traj, traj_len), 32), src / "wall_locations.pth")
    for i in range(n_traj):
        frames = torch.randint(0, 256, (traj_len, 3, 8, 8), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{i:03d}.pth")
    convert_frames(src, tmp_path / "v3", split_ratio=0.5, preset="ultrafast")
    dset = TwoRoomDataset(data_path=str(tmp_path / "v3" / "train"), normalize_action=False)
    assert isinstance(dset[0][3]["wall_location"], torch.Tensor)  # the loader's currency

    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS)])
    try:
        random.seed(0)
        spec = prepare_task_spec("dset", make_ctx(env, dset=dset, env_name="tworoom"))
        assert spec.params[0] == {"door_location": 30, "wall_location": 32}
        path = tmp_path / "task_spec.npz"
        spec.save(path)
        assert TaskSpec.load(path, "tworoom").params == spec.params
    finally:
        env.close()


def test_from_file_requires_path(env):
    with pytest.raises(ValueError, match="task_spec_path"):
        prepare_task_spec("file", make_ctx(env))


def test_from_segments(env, tmp_path):
    rng = np.random.RandomState(0)
    traj_len = 4
    segments = []
    for i in range(5):
        actions = rng.uniform(-0.2, 0.2, size=(traj_len, 2)).astype(np.float32)
        init = rng.uniform(-1, 1, size=2).astype(np.float32)
        states = np.vstack([init, init + np.cumsum(actions, axis=0)])
        segments.append({"states": states, "actions": actions, "shape": f"seg_{i}"})
    path = tmp_path / "segments.pkl"
    with open(path, "wb") as f:
        pickle.dump({"segments": segments, "traj_len": traj_len}, f)

    ctx = make_ctx(
        env,
        segments_path=str(path),
        env_kwargs_override={"color": "red", "goal_color": "green"},
        goal_H=999,  # must be overridden by the file's traj_len
    )
    targets = prepare_task_spec("segments", ctx)
    assert targets.goal_H == traj_len
    assert targets.state_0.shape == (N_EVALS, 2)
    assert targets.gt_actions is not None
    assert targets.gt_actions.shape == (N_EVALS, traj_len // FRAMESKIP, FRAMESKIP * 2)
    assert_reachability(targets)
    # color overrides folded into every episode's reset params
    for member in env.envs:
        info = member.reset_params[-1]
        assert info["color"] == "red"
        assert info["goal_color"] == "green"
        assert info["shape"].startswith("seg_")


def test_segments_file_too_short_raises(env, tmp_path):
    segments = [{"states": np.zeros((3, 2)), "actions": np.zeros((2, 2), dtype=np.float32)}] * 2
    path = tmp_path / "segments.pkl"
    with open(path, "wb") as f:
        pickle.dump({"segments": segments, "traj_len": 2}, f)
    with pytest.raises(ValueError, match="fewer than n_evals"):
        prepare_task_spec("segments", make_ctx(env, segments_path=str(path)))


def test_segments_determinism_across_calls(env, tmp_path):
    """The segments source samples with its own Random(seed), independent of
    the global RNG state."""
    rng = np.random.RandomState(1)
    segments = []
    for _i in range(6):
        actions = rng.uniform(-0.2, 0.2, size=(2, 2)).astype(np.float32)
        init = rng.uniform(-1, 1, size=2).astype(np.float32)
        states = np.vstack([init, init + np.cumsum(actions, axis=0)])
        segments.append({"states": states, "actions": actions})
    path = tmp_path / "segments.pkl"
    with open(path, "wb") as f:
        pickle.dump({"segments": segments, "traj_len": 2}, f)

    random.seed(11)
    first = prepare_task_spec("segments", make_ctx(env, segments_path=str(path)))
    random.seed(999)
    second = prepare_task_spec("segments", make_ctx(env, segments_path=str(path)))
    assert np.array_equal(first.state_0, second.state_0)


def test_unknown_source_raises(env):
    with pytest.raises(ValueError, match="Unknown task_source"):
        prepare_task_spec("maze_dist", make_ctx(env))


def test_pusht_stats_stub():
    stub = make_pusht_stats_stub(transform=lambda x: x)
    assert stub.action_dim == 2
    assert stub.state_mean.shape == (5,)
    assert stub.proprio_std.shape == (4,)
    assert isinstance(TaskSpec.__dataclass_fields__, dict)  # sanity: dataclass API
    # a checkpoint's statistics take the place of the constants
    stats = {
        "action_mean": [0.5, 0.5],
        "action_std": [2.0, 2.0],
        "state_mean": [0.0] * 7,
        "state_std": [1.0] * 7,
        "proprio_mean": [0.0] * 4,
        "proprio_std": [3.0] * 4,
    }
    stub = make_pusht_stats_stub(transform=lambda x: x, norm_stats=stats)
    assert torch.equal(stub.action_std, torch.tensor([2.0, 2.0]))
    assert stub.state_mean.shape == (7,) and stub.action_dim == 2


def test_pointmaze_recorded_uses_pose_without_replaying_actions(env):
    dataset: Any = ph.DummyDset()
    dataset.stored_frameskip = FRAMESKIP
    dataset.states = torch.arange(len(dataset) * 40 * 2).reshape(len(dataset), 40, 2).float()
    dataset.actions = torch.ones(len(dataset), 40, FRAMESKIP * 2)
    dataset.get_seq_length = lambda index: 40
    ctx = make_ctx(env, dset=dataset)
    random.seed(9)
    task = prepare_task_spec("pointmaze_recorded", ctx)
    np.testing.assert_array_equal(state_g(task) - task.state_0, 4)
    np.testing.assert_array_equal(goal_obs(task)["proprio"][:, 0], task.state_g)
    assert task.gt_actions is not None
    assert task.gt_actions.shape == (N_EVALS, 2, 4)
    random.seed(9)
    repeated = prepare_task_spec("pointmaze_recorded", ctx)
    np.testing.assert_array_equal(repeated.state_0, task.state_0)


@pytest.mark.parametrize("goal_H,frameskip", [(0, 2), (3, 2), (4, 0)])
def test_pointmaze_recorded_rejects_invalid_horizon(env, goal_H, frameskip):
    dataset: Any = ph.DummyDset()
    dataset.stored_frameskip = frameskip
    with pytest.raises(ValueError, match="positive and divisible"):
        prepare_task_spec(
            "pointmaze_recorded", make_ctx(env, dset=dataset, goal_H=goal_H, frameskip=frameskip)
        )


def test_pointmaze_recorded_requires_loader(env):
    with pytest.raises(ValueError, match="egocentric planning dataset loader"):
        prepare_task_spec("pointmaze_recorded", make_ctx(env))


def test_recorded_minimum_distance_retries_and_report(env, caplog):
    dataset: Any = ph.DummyDset()
    dataset.stored_frameskip = FRAMESKIP
    dataset.states = torch.arange(len(dataset) * 40 * 2).reshape(len(dataset), 40, 2).float()
    dataset.actions = torch.ones(len(dataset), 40, FRAMESKIP * 2)
    dataset.get_seq_length = lambda index: 40
    ctx = make_ctx(env, dset=dataset)
    ctx.min_goal_distance = 5
    with caplog.at_level("INFO"):
        task = prepare_task_spec("pointmaze_recorded", ctx)
    assert np.all(np.linalg.norm(state_g(task) - task.state_0, axis=1) >= 5)
    assert "accepted" in caplog.text
    ctx.min_goal_distance = 6
    with pytest.raises(ValueError, match="too few recorded goal pairs"):
        prepare_task_spec("pointmaze_recorded", ctx)


class _WindowDset(ph.DummyDset):
    """DummyDset with ``get_frames``; records the frames read and fails on a
    whole-trajectory read."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reads: list[range] = []

    def get_seq_length(self, idx):
        return self._trajs[idx][0]["visual"].shape[0]

    def get_frames(self, idx, frames):
        self.reads.append(frames)
        obs, act, state, params = self._trajs[idx]
        rows = list(frames)
        return {k: v[rows] for k, v in obs.items()}, act[rows], state[rows], params

    def __getitem__(self, idx):
        raise AssertionError("whole-trajectory read")


@pytest.mark.parametrize("source", ["dset", "random_action"])
def test_from_dset_reads_only_each_segment(env, source):
    """With get_frames, each task reads only its segment (through a split's index
    map) and gets the same task as a whole-trajectory read sliced."""
    windowed = _WindowDset(n_traj=4, traj_len=30)
    split = TrajSubset(windowed, [3, 1, 0, 2])
    whole = TrajSubset(ph.DummyDset(n_traj=4, traj_len=30), [3, 1, 0, 2])
    random.seed(0), torch.manual_seed(0)
    got = prepare_task_spec(source, make_ctx(env, dset=split))
    random.seed(0), torch.manual_seed(0)
    want = prepare_task_spec(source, make_ctx(env, dset=whole))
    assert windowed.reads and all(len(r) <= GOAL_H + 1 for r in windowed.reads)
    np.testing.assert_array_equal(got.state_0, want.state_0)
    np.testing.assert_array_equal(state_g(got), state_g(want))
    assert got.params == want.params
    if source == "dset":
        torch.testing.assert_close(got.gt_actions, want.gt_actions)


def test_rows_are_the_tasks_one_by_one(env):
    """``rows()`` hands the gym env one Task per episode: the start, params,
    goal state and the stored goal frame, squeezed to a single frame."""
    spec = prepare_task_spec("random_state", make_ctx(env))
    rows = spec.rows()
    assert len(rows) == len(spec)
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(row.state_0, spec.state_0[i])
        np.testing.assert_array_equal(row.state_g, state_g(spec)[i])
        assert row.params == spec.params[i]
        assert row.goal_obs is not None
        for key, val in goal_obs(spec).items():
            np.testing.assert_array_equal(row.goal_obs[key], val[i, 0])
    text = replace(spec, goal=TextGoal("push the block"))
    assert all(row.goal_obs is None and row.state_g is not None for row in text.rows())

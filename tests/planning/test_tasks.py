import json
import pickle
import random
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.data.envs.pusht import make_pusht_stats_stub  # noqa: E402
from jepa_agent.envs.config import EnvConfig  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.goals import ObsGoal, TextGoal  # noqa: E402
from jepa_agent.modalities import Modality  # noqa: E402
from jepa_agent.planning.tasks import (  # noqa: E402
    TaskContext,
    TaskSpec,
    prepare_task_spec,
)

N_EVALS = 3
GOAL_H = 4


@pytest.fixture
def env():
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS)])
    yield env
    env.close()


def make_ctx(env, **overrides):
    kwargs = {
        "dset": ph.DummyDset(),
        "env": env,
        "environment": EnvConfig(name="dummy"),
        "preprocessor": ph.make_preprocessor(),
        "eval_seed": [1, 2, 3],
        "n_evals": N_EVALS,
        "goal_H": GOAL_H,
        "seed": 7,
    }
    kwargs.update(overrides)
    return TaskContext(**kwargs)


def assert_reachability(targets):
    """state_g must equal state_0 plus the (identity-normalized) action sum."""
    assert targets.reference_actions is not None
    total = torch.from_numpy(targets.reference_actions.sum(axis=1))
    expected = torch.tensor(targets.state_0, dtype=torch.float32) + total
    assert torch.allclose(torch.tensor(targets.state_g, dtype=torch.float32), expected, atol=1e-5)


def test_from_dset_shapes_and_replay(env):
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    assert targets.env_name == "dummy"
    assert isinstance(targets.goal, ObsGoal)
    assert all(isinstance(key, Modality) for key in targets.goal.obs)
    assert targets.goal.obs[Modality.VISUAL].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    assert targets.goal.obs[Modality.PROPRIO].shape == (N_EVALS, 1, 2)
    assert targets.reference_actions is not None
    assert targets.reference_actions.shape == (N_EVALS, GOAL_H, 2)
    assert targets.goal_H == GOAL_H
    assert_reachability(targets)
    # goal obs is the endpoint of the env replay
    assert np.allclose(targets.goal.obs[Modality.PROPRIO][:, 0], targets.state_g, atol=1e-5)
    # the dataset's per-trajectory params reached every member env's reset, and ride on the targets
    for member in env.envs:
        assert member.reset_params and "shape" in member.reset_params[-1]
    assert len(targets.params) == N_EVALS and all("shape" in p for p in targets.params)


def test_from_dset_rng_determinism(env):
    random.seed(0)
    first = prepare_task_spec("dset", make_ctx(env))
    random.seed(0)
    second = prepare_task_spec("dset", make_ctx(env))
    assert np.array_equal(first.state_0, second.state_0)
    assert np.array_equal(first.state_g, second.state_g)
    assert first.reference_actions is not None and second.reference_actions is not None
    assert np.array_equal(first.reference_actions, second.reference_actions)


def test_from_random_action_differs_from_dset(env):
    random.seed(0)
    dset_targets = prepare_task_spec("dset", make_ctx(env))
    random.seed(0)
    rand_targets = prepare_task_spec("random_action", make_ctx(env))
    assert np.array_equal(dset_targets.state_0, rand_targets.state_0)
    assert dset_targets.reference_actions is not None and rand_targets.reference_actions is not None
    assert not np.array_equal(dset_targets.reference_actions, rand_targets.reference_actions)
    assert_reachability(rand_targets)


def test_from_random_state(env):
    random.seed(0)
    ctx = make_ctx(env)
    targets = prepare_task_spec("random_state", ctx)
    assert isinstance(targets.goal, ObsGoal)
    assert targets.reference_actions is None
    assert targets.goal.obs[Modality.VISUAL].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    # states come from each member env's seeded samplers
    single = ph.DummyAgentEnv()
    for i, seed in enumerate(ctx.eval_seed):
        init = single.sample_random_start_state(seed)
        goal = single.sample_random_goal_state(seed, init)
        assert np.allclose(targets.state_0[i], init)
        assert np.allclose(targets.state_g[i], goal)


def test_from_file_round_trip(env, tmp_path):
    random.seed(0)
    targets = prepare_task_spec("dset", make_ctx(env))
    path = tmp_path / "task_spec.npz"
    targets.save(path, save_trajectories=True)

    loaded = prepare_task_spec(
        "file", make_ctx(env, task_spec_path=str(path), load_task_trajectories=True)
    )
    assert loaded.env_name == "dummy"
    assert np.array_equal(loaded.state_0, targets.state_0)
    assert np.array_equal(loaded.state_g, targets.state_g)
    assert isinstance(loaded.goal, ObsGoal)
    assert isinstance(targets.goal, ObsGoal)
    assert all(isinstance(key, Modality) for key in loaded.goal.obs)
    assert set(loaded.goal.obs) == set(targets.goal.obs)
    assert np.array_equal(loaded.goal.obs[Modality.VISUAL], targets.goal.obs[Modality.VISUAL])
    assert loaded.reference_actions is not None and targets.reference_actions is not None
    assert np.array_equal(loaded.reference_actions, targets.reference_actions)
    assert loaded.goal_H == targets.goal_H
    assert loaded.params == targets.params


def test_saved_spec_has_no_pickled_objects(env, tmp_path):
    random.seed(0)
    targets = prepare_task_spec("random_state", make_ctx(env))  # gt_actions is None
    path = tmp_path / "task_spec.npz"
    targets.save(path)
    with np.load(path, allow_pickle=False) as data:  # would raise on an object array
        assert "gt_actions" not in data.files
    assert TaskSpec.load(path, EnvConfig(name="dummy")).reference_actions is None


def test_load_refuses_another_envs_spec(env, tmp_path):
    random.seed(0)
    path = tmp_path / "task_spec.npz"
    prepare_task_spec("dset", make_ctx(env)).save(path)
    with pytest.raises(ValueError, match="config mismatch"):
        TaskSpec.load(path, EnvConfig(name="pusht"))
    with pytest.raises(ValueError, match="config mismatch"):
        prepare_task_spec(
            "file", make_ctx(env, environment=EnvConfig(name="pusht"), task_spec_path=str(path))
        )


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
    assert targets.reference_actions is not None
    assert targets.reference_actions.shape == (N_EVALS, traj_len, 2)
    assert_reachability(targets)
    # color overrides folded into every episode's reset params
    for member in env.envs:
        info = member.reset_params[-1]
        assert info["color"] == "red"
        assert info["goal_color"] == "green"
        assert info["shape"].startswith("seg_")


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


@pytest.mark.parametrize("source", ["dset", "random_action", "random_state"])
def test_overrides_apply_before_preparing_every_source(env, source):
    random.seed(0)
    override = {"color": "Red", "shape": "L", "goal_color": None}
    ctx = make_ctx(env, env_kwargs_override=override)
    recorded = {"shape": "T", "goal_color": "Green"}
    assert ctx.episode_params(recorded) == override
    assert recorded == {"shape": "T", "goal_color": "Green"}
    task = prepare_task_spec(source, ctx)
    assert all(params == override for params in task.params)
    assert all(member.reset_params[-1] == override for member in env.envs)


def test_endpoint_task_shares_config_and_needs_no_trajectories(env, tmp_path):
    task = prepare_task_spec("dset", make_ctx(env))
    task.save(tmp_path / "first.npz")
    task.save(tmp_path / "second.npz")
    assert len(list(tmp_path.glob("env-*.yaml"))) == 1
    loaded = TaskSpec.load(tmp_path / "first.npz")
    assert loaded.reference_actions is None
    assert loaded.seeds == task.seeds
    assert loaded.environment == task.environment
    assert isinstance(loaded.goal, ObsGoal)
    assert isinstance(task.goal, ObsGoal)
    np.testing.assert_array_equal(loaded.goal.obs[Modality.VISUAL], task.goal.obs[Modality.VISUAL])
    assert not list(tmp_path.glob("*.trajectories"))
    with np.load(tmp_path / "first.npz", allow_pickle=False) as data:
        assert set(data.files) == {"meta", "state_0", "state_g", "obs_g.visual", "obs_g.proprio"}


def test_task_rejects_changed_semantics_and_edited_config(env, tmp_path):
    from dataclasses import replace

    task = prepare_task_spec("random_state", make_ctx(env))
    task.environment = EnvConfig(name="dummy", kwargs={"color": "Red"}, corruption="dark")
    path = tmp_path / "task.npz"
    task.save(path)
    for incompatible in (
        replace(task.environment, kwargs={"color": "Blue"}),
        replace(task.environment, corruption=None),
        replace(task.environment, corruption_seed=11),
    ):
        with pytest.raises(ValueError, match="config mismatch"):
            TaskSpec.load(path, incompatible)
    replace(task.environment, kwargs={"color": "Blue"}).save(next(tmp_path.glob("env-*.yaml")))
    with pytest.raises(ValueError, match="config has changed"):
        TaskSpec.load(path)


def test_trajectory_tasks_select_captured_frames_without_replay(env, tmp_path, monkeypatch):
    task = prepare_task_spec("dset", make_ctx(env))
    assert task.demonstrations is not None
    paths = []
    for index, trajectory in enumerate(task.demonstrations):
        path = tmp_path / f"episode-{index}.npz"
        trajectory.save(path)
        paths.append(str(path))

    def unexpected(*args, **kwargs):
        raise AssertionError("A recorded trajectory task must not replay or sample a dataset")

    monkeypatch.setattr(env, "reset", unexpected)
    monkeypatch.setattr(env, "step", unexpected)
    ctx = make_ctx(env, dset=None, trajectory_paths=paths, trajectory_start=1, goal_H=2)
    selected = prepare_task_spec("trajectories", ctx)
    assert isinstance(selected.goal, ObsGoal)
    reference_actions = selected.reference_actions
    assert reference_actions is not None
    for index, original in enumerate(task.demonstrations):
        assert original.states is not None
        np.testing.assert_array_equal(selected.state_0[index], original.states[1])
        np.testing.assert_array_equal(selected.state_g[index], original.states[3])
        np.testing.assert_array_equal(
            selected.goal.obs[Modality.VISUAL][index, 0], original.observations[Modality.VISUAL][3]
        )
        np.testing.assert_array_equal(reference_actions[index], original.actions[1:3])
    # Selecting another task leaves the original trajectory intact.
    assert all(len(traj.actions) == GOAL_H for traj in task.demonstrations)


def test_demonstration_reference_detects_changed_data(env, tmp_path):
    task = prepare_task_spec("dset", make_ctx(env))
    path = tmp_path / "task.npz"
    task.save(path, save_trajectories=True)
    loaded = TaskSpec.load(path, load_trajectories=True)
    np.testing.assert_array_equal(loaded.reference_actions, task.reference_actions)
    trajectory_path = next((tmp_path / "task.trajectories").glob("*.npz"))
    with trajectory_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Demonstration has changed"):
        TaskSpec.load(path, load_trajectories=True)
    # Endpoints remain usable without loading the optional demonstration data.
    TaskSpec.load(path)


@pytest.mark.parametrize("source", ["dset", "random_action", "random_state"])
def test_real_tworoom_data_has_portable_params_and_correct_layout(tmp_path, source):
    from jepa_agent.data.envs.tworoom import TwoRoomDataset
    from jepa_agent.envs.tworoom.wrapper import TwoRoomAgentEnv

    data_path = tmp_path / "data"
    (data_path / "obses").mkdir(parents=True)
    torch.save(torch.ones((1, 6, 2)) * 15, data_path / "states.pth")
    torch.save(torch.zeros((1, 6, 2)), data_path / "actions.pth")
    torch.save(torch.full((1, 6), 45), data_path / "wall_locations.pth")
    torch.save(torch.full((1, 6), 12), data_path / "door_locations.pth")
    torch.save(torch.zeros((6, 3, 8, 8)), data_path / "obses" / "episode_000.pth")
    dset = TwoRoomDataset(data_path=str(data_path))
    assert dset[0][3] == {"wall_location": 45, "door_location": 12}
    assert all(type(value) is int for value in dset[0][3].values())
    env = SyncVectorAgentEnv([lambda: TwoRoomAgentEnv(render_size=16)])
    try:
        ctx = make_ctx(
            env,
            dset=dset,
            n_evals=1,
            eval_seed=[2],
            environment=EnvConfig(name="tworoom", kwargs={"render_size": 16}),
        )
        random.seed(0)
        task = prepare_task_spec(source, ctx)
        task.save(tmp_path / "task.npz")  # used to fail on torch layout scalars
        assert TaskSpec.load(tmp_path / "task.npz").params == task.params
        if source == "random_state":
            assert (task.state_0[0, 0] < 45) != (task.state_g[0, 0] < 45)
            env.reset([99], np.array([[15.0, 15.0]]), [{"wall_location": 22}])
            random.seed(0)
            repeated = prepare_task_spec(source, ctx)
            np.testing.assert_array_equal(task.state_0, repeated.state_0)
            np.testing.assert_array_equal(task.state_g, repeated.state_g)
    finally:
        env.close()


def test_saved_task_rejects_new_episode_overrides(env, tmp_path):
    path = tmp_path / "task.npz"
    prepare_task_spec("random_state", make_ctx(env)).save(path)
    with pytest.raises(ValueError, match="cannot accept env_kwargs_override"):
        prepare_task_spec(
            "file", make_ctx(env, task_spec_path=str(path), env_kwargs_override={"shape": "L"})
        )


def test_legacy_task_needs_regeneration(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, meta='{"env_name": "pusht"}')
    with pytest.raises(ValueError, match="regenerate"):
        TaskSpec.load(path)


def test_version_two_observation_task_still_loads_with_enum_keys(env, tmp_path):
    task = prepare_task_spec("random_state", make_ctx(env))
    assert isinstance(task.goal, ObsGoal)
    path = tmp_path / "task.npz"
    task.save(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "meta"}
        meta = json.loads(str(data["meta"]))
    meta["version"] = 2
    del meta["goal"]
    np.savez(path, meta=json.dumps(meta), **arrays)
    loaded = TaskSpec.load(path)
    assert isinstance(loaded.goal, ObsGoal)
    assert all(isinstance(key, Modality) for key in loaded.goal.obs)
    np.testing.assert_array_equal(loaded.goal.obs[Modality.VISUAL], task.goal.obs[Modality.VISUAL])


def test_text_goal_round_trip_needs_no_goal_observations(env, tmp_path):
    task = replace(
        prepare_task_spec("random_state", make_ctx(env)),
        goal=TextGoal("Push the block into the marked region"),
    )
    path = tmp_path / "task.npz"
    task.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"meta", "state_0", "state_g"}
    loaded = TaskSpec.load(path)
    assert loaded.goal == task.goal
    np.testing.assert_array_equal(loaded.state_g, task.state_g)


def test_goal_batch_must_match_reset_states(env):
    task = prepare_task_spec("random_state", make_ctx(env))
    with pytest.raises(ValueError, match="task batch size"):
        replace(task, goal=ObsGoal(obs={Modality.PROPRIO: np.zeros((1, 1, 2))}))

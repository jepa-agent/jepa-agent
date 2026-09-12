import pickle
import random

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
    prepare_episode,
    read_evaluation,
    save_evaluation,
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


def reference_actions(inputs):
    trajectories = inputs["trajectories"]
    return None if trajectories is None else np.stack([traj.actions for traj in trajectories])


def save_inputs(inputs, path, **kwargs):
    environment = kwargs.pop("environment", EnvConfig(name="dummy"))
    save_evaluation(path, environment=environment, **inputs, **kwargs)


def assert_reachability(targets):
    """state_g must equal state_0 plus the (identity-normalized) action sum."""
    assert reference_actions(targets) is not None
    total = torch.from_numpy(reference_actions(targets).sum(axis=1))
    expected = torch.tensor(targets["state_0"], dtype=torch.float32) + total
    assert torch.allclose(
        torch.tensor(targets["eval_goals"], dtype=torch.float32), expected, atol=1e-5
    )


def test_from_dset_shapes_and_replay(env):
    random.seed(0)
    targets = prepare_episode("dset", make_ctx(env))
    assert isinstance(targets["goal"], ObsGoal)
    assert all(isinstance(key, Modality) for key in targets["goal"].obs)
    assert targets["goal"].obs[Modality.VISUAL].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    assert targets["goal"].obs[Modality.PROPRIO].shape == (N_EVALS, 1, 2)
    assert reference_actions(targets) is not None
    assert reference_actions(targets).shape == (N_EVALS, GOAL_H, 2)
    assert targets["goal_H"] == GOAL_H
    assert_reachability(targets)
    # goal obs is the endpoint of the env replay
    assert np.allclose(
        targets["goal"].obs[Modality.PROPRIO][:, 0], targets["eval_goals"], atol=1e-5
    )
    # the dataset's per-trajectory params reached every member env's reset, and ride on the targets
    for member in env.envs:
        assert member.reset_params and "shape" in member.reset_params[-1]
    assert len(targets["params"]) == N_EVALS and all("shape" in p for p in targets["params"])


def test_from_dset_rng_determinism(env):
    random.seed(0)
    first = prepare_episode("dset", make_ctx(env))
    random.seed(0)
    second = prepare_episode("dset", make_ctx(env))
    assert np.array_equal(first["state_0"], second["state_0"])
    assert np.array_equal(first["eval_goals"], second["eval_goals"])
    assert reference_actions(first) is not None and reference_actions(second) is not None
    assert np.array_equal(reference_actions(first), reference_actions(second))


def test_from_random_action_differs_from_dset(env):
    random.seed(0)
    dset_targets = prepare_episode("dset", make_ctx(env))
    random.seed(0)
    rand_targets = prepare_episode("random_action", make_ctx(env))
    assert np.array_equal(dset_targets["state_0"], rand_targets["state_0"])
    assert (
        reference_actions(dset_targets) is not None and reference_actions(rand_targets) is not None
    )
    assert not np.array_equal(reference_actions(dset_targets), reference_actions(rand_targets))
    assert_reachability(rand_targets)


def test_from_random_state(env):
    random.seed(0)
    ctx = make_ctx(env)
    targets = prepare_episode("random_state", ctx)
    assert isinstance(targets["goal"], ObsGoal)
    assert reference_actions(targets) is None
    assert targets["goal"].obs[Modality.VISUAL].shape == (N_EVALS, 1, ph.RENDER, ph.RENDER, 3)
    # states come from each member env's seeded samplers
    single = ph.DummyAgentEnv()
    for i, seed in enumerate(ctx.eval_seed):
        init = single.sample_random_start_state(seed)
        goal = single.sample_random_goal_state(seed, init)
        assert np.allclose(targets["state_0"][i], init)
        assert np.allclose(targets["eval_goals"][i], goal)


@pytest.mark.parametrize("source", ["dset", "random_state"])
def test_saved_evaluation_round_trip(env, tmp_path, source):
    random.seed(0)
    inputs = prepare_episode(source, make_ctx(env))
    inputs["seeds"] = [123, 456, 789]
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path, save_trajectories=True)
    loaded = prepare_episode(
        "file", make_ctx(env, evaluation_path=str(path), load_trajectories=True)
    )
    for key in ("state_0", "eval_goals"):
        np.testing.assert_array_equal(loaded[key], inputs[key])
        assert loaded[key].dtype == inputs[key].dtype
    assert loaded["params"] == inputs["params"]
    assert loaded["seeds"] == inputs["seeds"]
    assert loaded["goal_H"] == inputs["goal_H"]
    assert all(isinstance(key, Modality) for key in loaded["goal"].obs)
    for key, value in inputs["goal"].obs.items():
        np.testing.assert_array_equal(loaded["goal"].obs[key], value)
    if source == "dset":
        np.testing.assert_array_equal(reference_actions(loaded), reference_actions(inputs))
    else:
        assert loaded["trajectories"] is None
    with np.load(tmp_path / "evaluation.goal.npz", allow_pickle=False) as data:
        assert set(data.files) == {"visual", "proprio"}
        assert all(data[key].dtype != object for key in data.files)


def test_from_file_requires_path(env):
    with pytest.raises(ValueError, match="evaluation_path"):
        prepare_episode("file", make_ctx(env))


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
    targets = prepare_episode("segments", ctx)
    assert targets["goal_H"] == traj_len
    assert targets["state_0"].shape == (N_EVALS, 2)
    assert reference_actions(targets) is not None
    assert reference_actions(targets).shape == (N_EVALS, traj_len, 2)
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
    first = prepare_episode("segments", make_ctx(env, segments_path=str(path)))
    random.seed(999)
    second = prepare_episode("segments", make_ctx(env, segments_path=str(path)))
    assert np.array_equal(first["state_0"], second["state_0"])


def test_unknown_source_raises(env):
    with pytest.raises(ValueError, match="Unknown task_source"):
        prepare_episode("maze_dist", make_ctx(env))


def test_pusht_stats_stub():
    stub = make_pusht_stats_stub(transform=lambda x: x)
    assert stub.action_dim == 2
    assert stub.state_mean.shape == (5,)
    assert stub.proprio_std.shape == (4,)


@pytest.mark.parametrize("source", ["dset", "random_action", "random_state"])
def test_overrides_apply_before_preparing_every_source(env, source):
    random.seed(0)
    override = {"color": "Red", "shape": "L", "goal_color": None}
    ctx = make_ctx(env, env_kwargs_override=override)
    recorded = {"shape": "T", "goal_color": "Green"}
    assert ctx.episode_params(recorded) == override
    assert recorded == {"shape": "T", "goal_color": "Green"}
    task = prepare_episode(source, ctx)
    assert all(params == override for params in task["params"])
    assert all(member.reset_params[-1] == override for member in env.envs)


def test_evaluations_share_environment_and_need_no_demonstrations(env, tmp_path):
    inputs = prepare_episode("dset", make_ctx(env))
    save_inputs(inputs, tmp_path / "first.yaml")
    save_inputs(inputs, tmp_path / "second.yaml")
    assert len(list(tmp_path.glob("env-*.yaml"))) == 1
    loaded = prepare_episode("file", make_ctx(env, evaluation_path=str(tmp_path / "first.yaml")))
    assert loaded["trajectories"] is None
    assert not list(tmp_path.glob("*.trajectories"))
    config = read_evaluation(tmp_path / "first.yaml")
    assert config["goal"]["path"] == str(tmp_path / "first.goal.npz")


def test_evaluation_rejects_changed_semantics_and_edited_config(env, tmp_path):
    from dataclasses import replace

    inputs = prepare_episode("random_state", make_ctx(env))
    environment = EnvConfig(name="dummy", kwargs={"color": "Red"}, corruption="dark")
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path, environment=environment)
    for incompatible in (
        replace(environment, kwargs={"color": "Blue"}),
        replace(environment, corruption=None),
        replace(environment, corruption_seed=11),
    ):
        with pytest.raises(ValueError, match="config mismatch"):
            prepare_episode(
                "file", make_ctx(env, evaluation_path=str(path), environment=incompatible)
            )
    replace(environment, kwargs={"color": "Blue"}).save(next(tmp_path.glob("env-*.yaml")))
    with pytest.raises(ValueError, match="config has changed"):
        prepare_episode("file", make_ctx(env, evaluation_path=str(path), environment=environment))


def test_trajectory_tasks_select_captured_frames_without_replay(env, tmp_path, monkeypatch):
    task = prepare_episode("dset", make_ctx(env))
    assert task["trajectories"] is not None
    paths = []
    for index, trajectory in enumerate(task["trajectories"]):
        path = tmp_path / f"episode-{index}.npz"
        trajectory.save(path)
        paths.append(str(path))

    def unexpected(*args, **kwargs):
        raise AssertionError("A recorded trajectory task must not replay or sample a dataset")

    monkeypatch.setattr(env, "reset", unexpected)
    monkeypatch.setattr(env, "step", unexpected)
    ctx = make_ctx(env, dset=None, trajectory_paths=paths, trajectory_start=1, goal_H=2)
    selected = prepare_episode("trajectories", ctx)
    assert isinstance(selected["goal"], ObsGoal)
    selected_actions = reference_actions(selected)
    assert selected_actions is not None
    for index, original in enumerate(task["trajectories"]):
        assert original.states is not None
        np.testing.assert_array_equal(selected["state_0"][index], original.states[1])
        np.testing.assert_array_equal(selected["eval_goals"][index], original.states[3])
        np.testing.assert_array_equal(
            selected["goal"].obs[Modality.VISUAL][index, 0],
            original.observations[Modality.VISUAL][3],
        )
        np.testing.assert_array_equal(selected_actions[index], original.actions[1:3])
    # Selecting another task leaves the original trajectory intact.
    assert all(len(traj.actions) == GOAL_H for traj in task["trajectories"])


def test_demonstration_reference_detects_changed_data(env, tmp_path):
    inputs = prepare_episode("dset", make_ctx(env))
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path, save_trajectories=True)
    ctx = make_ctx(env, evaluation_path=str(path), load_trajectories=True)
    loaded = prepare_episode("file", ctx)
    np.testing.assert_array_equal(reference_actions(loaded), reference_actions(inputs))
    trajectory_path = next((tmp_path / "evaluation.trajectories").glob("*.npz"))
    with trajectory_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="data has changed"):
        prepare_episode("file", ctx)
    prepare_episode("file", make_ctx(env, evaluation_path=str(path)))


def test_captured_goal_reference_detects_changed_data(env, tmp_path):
    path = tmp_path / "evaluation.yaml"
    save_inputs(prepare_episode("random_state", make_ctx(env)), path)
    with (tmp_path / "evaluation.goal.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="data has changed"):
        prepare_episode("file", make_ctx(env, evaluation_path=str(path)))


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
        task = prepare_episode(source, ctx)
        path = tmp_path / "evaluation.yaml"
        save_inputs(task, path, environment=ctx.environment)
        ctx.evaluation_path = str(path)
        assert prepare_episode("file", ctx)["params"] == task["params"]
        if source == "random_state":
            assert (task["state_0"][0, 0] < 45) != (task["eval_goals"][0, 0] < 45)
            env.reset([99], np.array([[15.0, 15.0]]), [{"wall_location": 22}])
            random.seed(0)
            repeated = prepare_episode(source, ctx)
            np.testing.assert_array_equal(task["state_0"], repeated["state_0"])
            np.testing.assert_array_equal(task["eval_goals"], repeated["eval_goals"])
    finally:
        env.close()


@pytest.mark.parametrize("source", ["file", "trajectories"])
def test_captured_goals_reject_new_episode_overrides(env, tmp_path, source):
    inputs = prepare_episode("dset", make_ctx(env))
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path, save_trajectories=True)
    paths = [str(path) for path in (tmp_path / "evaluation.trajectories").glob("*.npz")]
    with pytest.raises(ValueError, match="cannot accept env_kwargs_override"):
        prepare_episode(
            source,
            make_ctx(
                env,
                evaluation_path=str(path),
                trajectory_paths=paths,
                env_kwargs_override={"shape": "L"},
            ),
        )


def test_text_goal_round_trip_needs_no_goal_observations(env, tmp_path):
    inputs = prepare_episode("random_state", make_ctx(env))
    inputs["goal"] = TextGoal("Push the block into the marked ${region}")
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path)
    assert not list(tmp_path.glob("*.npz"))
    loaded = prepare_episode("file", make_ctx(env, evaluation_path=str(path)))
    assert loaded["goal"] == inputs["goal"]
    np.testing.assert_array_equal(loaded["eval_goals"], inputs["eval_goals"])


def test_goal_batch_must_match_reset_states(env, tmp_path):
    inputs = prepare_episode("random_state", make_ctx(env))
    inputs["goal"] = ObsGoal(obs={Modality.PROPRIO: np.zeros((1, 1, 2))})
    path = tmp_path / "evaluation.yaml"
    save_inputs(inputs, path)
    with pytest.raises(ValueError, match="evaluation batch size"):
        prepare_episode("file", make_ctx(env, evaluation_path=str(path)))

"""Interface-level tests: the episode-driver contract, with dummy components."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402

from jepa_agent.action_space import ActionSpaceSpec  # noqa: E402
from jepa_agent.agents.adaptation import Adaptation, NullAdaptation  # noqa: E402
from jepa_agent.agents.base import BaseAgent, Context, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.agents.episode import BatchEpisode, Feedback, run_episode  # noqa: E402
from jepa_agent.agents.executor import Executor  # noqa: E402
from jepa_agent.agents.planner import PlannerAgent, PlannerLike  # noqa: E402

SUCCESS_DIST = 0.1
MAX_REPLANS = 8
SPEC = ActionSpaceSpec(  # identity normalization at frameskip 1
    frameskip=1,
    env_action_dim=2,
    action_mean=np.zeros(2, dtype=np.float32),
    action_std=np.ones(2, dtype=np.float32),
)


def make_obs(positions):
    positions = np.asarray(positions, dtype=np.float32)
    b = positions.shape[0]
    return {
        "visual": np.zeros((b, 1, 4, 4, 3), dtype=np.uint8),
        "proprio": positions[:, None, :],
    }


class PointExecutor:
    """Point-mass execution: state += env action; success within SUCCESS_DIST
    of goal. Env-native and replays nothing — an incremental executor is
    enough to pin the contract."""

    def __init__(self, init_states, goal_states):
        self.state = np.asarray(init_states, dtype=np.float32)
        self.goal = np.asarray(goal_states, dtype=np.float32)
        self._done = np.zeros(len(self.state), dtype=bool)
        self._replans = 0

    def execute(self, env_actions: np.ndarray) -> Feedback:
        frames = [self.state[:, None, :].copy()]
        for t in range(env_actions.shape[1]):
            self.state = self.state + env_actions[:, t]
            frames.append(self.state[:, None, :].copy())
        self._done |= np.linalg.norm(self.state - self.goal, axis=-1) < SUCCESS_DIST
        proprio = np.concatenate(frames, axis=1)
        obs = {
            "visual": np.zeros((*proprio.shape[:2], 4, 4, 3), dtype=np.uint8),
            "proprio": proprio,
        }
        self._replans += 1
        return Feedback(obs=obs, done=self._done.copy(), replan_idx=self._replans - 1)

    def finished(self) -> bool:
        return bool(np.all(self._done))


class GreedyAgent(BaseAgent):
    """Steps straight at the goal, at most 0.6 per axis; reads only last_obs."""

    def __init__(self, **kwargs):
        super().__init__(n_taken_fs_actions=1, **kwargs)
        self.seen_obs = []

    def reset(self, goal):
        if not isinstance(goal, ObsGoal):
            raise TypeError(type(goal).__name__)
        self._goal = torch.as_tensor(goal.obs["proprio"][:, -1])
        super().reset(goal)

    def act(self, episode):
        self.seen_obs.append(episode.last_obs)
        cur = torch.as_tensor(episode.last_obs["proprio"][:, -1])
        return torch.clamp(self._goal - cur, -0.6, 0.6).unsqueeze(1)


class RecordingAdaptation:
    def __init__(self):
        self.episodes = 0
        self.feedbacks = []

    def begin_episode(self):
        self.episodes += 1

    def on_feedback(self, proposed, executed, feedback):
        self.feedbacks.append((proposed.clone(), executed.clone(), feedback))
        return {"adapt_metric": float(feedback.replan_idx)}


def make_setup(**agent_kwargs):
    executor = PointExecutor([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]])
    agent = GreedyAgent(**agent_kwargs)
    return agent, executor


def drive(agent, executor, max_replans=MAX_REPLANS):
    return run_episode(
        agent,
        executor,
        make_obs(executor.state),
        ObsGoal(make_obs(executor.goal)),
        SPEC,
        max_replans=max_replans,
    )


def test_episode_runs_until_all_done():
    agent, executor = make_setup()
    episode = drive(agent, executor)

    # sample 0 succeeds after 1 replan, sample 1 after 2
    assert episode.num_replans == 2
    assert episode.executed.shape == (2, 2, 2)
    assert np.array_equal(episode.fs_actions_to_success, [1.0, 2.0])  # derived from done flips
    assert episode.done.all() and executor.finished()
    # done rows are masked by the driver: sample 0's second action is the
    # env no-op (identity normalization: literal zero)
    assert torch.all(episode.executed[0, 1] == 0)
    assert not torch.all(episode.executed[1, 1] == 0)
    # observe step: the agent saw the executor's feedback, not its own plan
    assert len(agent.seen_obs) == 2
    assert np.allclose(agent.seen_obs[1]["proprio"][1, -1], [0.6, 0.0])
    # per-replan logs, counted after recording
    assert [entry["replan"] for entry in episode.logs] == [1, 2]
    # obs buffer: one fs-stride frame per executed action, plus obs_0
    assert episode.observed["proprio"].shape == (2, 3, 2)
    assert np.allclose(episode.last_obs["proprio"][:, 0], executor.state)


def test_empty_budget_returns_empty_episode():
    agent, executor = make_setup()
    episode = drive(agent, executor, max_replans=0)
    assert episode.num_replans == 0
    assert episode.executed.shape == (2, 0, 2)
    assert np.all(episode.fs_actions_to_success == np.inf)


def test_adaptation_events_and_logs():
    adaptation = RecordingAdaptation()
    agent, executor = make_setup(adaptation=adaptation)
    episode = drive(agent, executor)

    assert adaptation.episodes == 1  # begin_episode at reset, once per episode
    assert len(adaptation.feedbacks) == 2  # on_feedback once per replan
    _proposed0, executed0, feedback0 = adaptation.feedbacks[0]
    assert isinstance(feedback0, Feedback)
    assert executed0.shape == (2, 1, 2)  # what actually ran, fs currency
    assert feedback0.obs["proprio"].shape[1] == 2  # n_taken_fs_actions * frameskip + 1 frames
    assert feedback0.done.tolist() == [True, False]
    assert all("adapt_metric" in entry for entry in episode.logs)
    assert isinstance(adaptation, Adaptation)


def test_null_adaptation_is_default():
    agent, executor = make_setup()
    assert isinstance(agent.adaptation, NullAdaptation)
    episode = drive(agent, executor)
    assert list(episode.logs[0]) == ["replan"]  # no adaptation logs


def test_max_replans_is_the_drivers_budget():
    agent, executor = make_setup()
    episode = drive(agent, executor, max_replans=1)
    assert episode.num_replans == 1
    assert episode.fs_actions_to_success[0] == 1.0 and episode.fs_actions_to_success[1] == np.inf


def test_budget_in_env_steps_and_loud_validation():
    spec = ActionSpaceSpec(  # 1 replan = n_taken_fs_actions(1) * frameskip(2) = 2 env steps
        frameskip=2,
        env_action_dim=1,
        action_mean=np.zeros(1, dtype=np.float32),
        action_std=np.ones(1, dtype=np.float32),
    )

    class StubAgent(BaseAgent):
        def act(self, episode):
            return torch.zeros(1, self.n_taken_fs_actions, episode.spec.action_dim)

    class StubExecutor:
        def __init__(self):
            self._replans = 0

        def execute(self, env_actions):
            t_env = env_actions.shape[1]
            proprio = np.arange(t_env + 1, dtype=np.float32).reshape(1, -1, 1)
            self._replans += 1
            return Feedback(
                obs={"proprio": proprio}, done=np.zeros(1, dtype=bool), replan_idx=self._replans - 1
            )

        def finished(self):
            return False

    obs_0 = {"proprio": np.zeros((1, 1, 1), dtype=np.float32)}
    goal = ObsGoal({"proprio": np.ones((1, 1, 1), dtype=np.float32)})
    args = (StubAgent(n_taken_fs_actions=1), StubExecutor(), obs_0, goal, spec)

    with pytest.raises(ValueError, match="max_replans or max_env_steps"):
        run_episode(*args)  # no budget at all
    with pytest.raises(ValueError, match="whole number of replans"):
        run_episode(*args, max_env_steps=3)
    with pytest.raises(ValueError, match="disagree"):
        run_episode(*args, max_replans=2, max_env_steps=2)  # 2 env steps = 1 replan

    episode = run_episode(*args, max_replans=1, max_env_steps=2)  # consistent pair
    assert episode.num_replans == 1
    # env-stride feedback (3 frames at frameskip 2) subsampled to fs stride
    assert episode.observed["proprio"].shape == (1, 2, 1)
    assert episode.last_obs["proprio"][0, 0, 0] == 2.0  # frame index 2 of the segment

    episode = run_episode(*args, max_env_steps=4)
    assert episode.num_replans == 2


def test_should_stop_self_terminates():
    class OneShot(GreedyAgent):
        def should_stop(self):
            return len(self.seen_obs) >= 1

    agent, executor = OneShot(), PointExecutor([[0.0, 0.0]], [[5.0, 0.0]])
    episode = drive(agent, executor)
    assert episode.num_replans == 1


def test_history_conditioned_agent_sees_executed_ground_truth():
    class HistoryAgent(GreedyAgent):
        def __init__(self):
            super().__init__()
            self.seen_history = []

        def act(self, episode):
            self.seen_history.append(episode.executed.clone())
            return super().act(episode)

    agent, executor = (
        HistoryAgent(),
        PointExecutor([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]]),
    )
    episode = drive(agent, executor)
    # the second act sees replan 0's block as EXECUTED (sample 0 not yet masked there)
    assert agent.seen_history[0].shape == (2, 0, 2)
    assert torch.equal(agent.seen_history[1], episode.executed[:, :1])


class ScriptedContextPlanner:
    """PlannerLike stub: straight at the goal in the first planned action,
    at most ``max_step`` per axis. Records every call."""

    def __init__(self, horizon_fs_actions, max_step=10.0):
        self.horizon_fs_actions = horizon_fs_actions
        self.max_step = max_step
        self.calls: list = []

    def plan(self, context, goal, warm_start=None, step=None):
        if not isinstance(goal, ObsGoal):
            raise TypeError(type(goal).__name__)
        self.calls.append(
            {
                "warm_start": None if warm_start is None else warm_start.clone(),
                "step": step,
                "context_frames": context.obs["proprio"].shape[1],
                "context_actions": context.actions.shape[1],
            }
        )
        cur = torch.as_tensor(np.asarray(context.obs["proprio"]), dtype=torch.float32)[:, -1]
        goal_p = torch.as_tensor(np.asarray(goal.obs["proprio"]), dtype=torch.float32)[:, -1]
        first = torch.clamp(goal_p - cur, -self.max_step, self.max_step)
        acts = torch.zeros(cur.shape[0], self.horizon_fs_actions, cur.shape[-1])
        acts[:, 0, :] = first
        return acts, np.full(cur.shape[0], np.inf)


def test_protocol_conformance():
    assert isinstance(PointExecutor([[0.0, 0.0]], [[1.0, 0.0]]), Executor)
    assert isinstance(ScriptedContextPlanner(horizon_fs_actions=3), PlannerLike)


def test_planner_agent_warm_start_and_goals():
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1)

    with pytest.raises(TypeError, match="TextGoal"):
        agent.reset(TextGoal("push the block"))

    executor = PointExecutor([[0.0, 0.0]], [[1.2, 0.0]])
    episode = drive(agent, executor)

    assert np.array_equal(episode.fs_actions_to_success, [2.0])
    # warm start: replan k+1 receives the unexecuted tail; step counter threads through
    assert [c["step"] for c in sub.calls] == [0, 1]
    assert sub.calls[0]["warm_start"] is None
    assert sub.calls[1]["warm_start"].shape == (1, 2, 2)
    # default n_context_fs_actions=0: single-frame contexts throughout
    assert [c["context_frames"] for c in sub.calls] == [1, 1]

    # reset clears the memo and counter
    agent.reset(ObsGoal(make_obs(executor.goal)))
    fresh = BatchEpisode(make_obs([[0.0, 0.0]]), max_replans=1, n_taken_fs_actions=1, spec=SPEC)
    agent.act(fresh)
    assert sub.calls[2]["warm_start"] is None and sub.calls[2]["step"] == 0


def test_planner_agent_n_taken_fs_actions_must_fit_horizon():
    sub = ScriptedContextPlanner(horizon_fs_actions=3)
    with pytest.raises(ValueError, match="horizon"):
        PlannerAgent(sub, n_taken_fs_actions=4)


def test_context_from_episode_history_and_truncation():
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1, n_context_fs_actions=2)
    executor = PointExecutor([[0.0, 0.0]], [[1.5, 0.0]])
    episode = drive(agent, executor)

    # truncated at the episode start, then growing up to k+1 frames / k actions
    assert [c["context_frames"] for c in sub.calls] == [1, 2, 3]
    assert [c["context_actions"] for c in sub.calls] == [0, 1, 2]

    # the builder returns the observed/executed tails
    context = Context.from_episode(episode, 2)
    assert np.array_equal(context.obs["proprio"], episode.observed["proprio"][:, -3:])
    assert torch.equal(context.actions, episode.executed[:, -2:])
    single = Context.from_episode(episode, 0)
    assert np.array_equal(single.obs["proprio"], episode.last_obs["proprio"])
    assert single.actions.shape == (1, 0, 2)

"""Interface-level tests: the episode-driver contract, with dummy components."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402

from jepa_agent.agents.action_space import ActionSpaceSpec  # noqa: E402
from jepa_agent.agents.adaptation import Adaptation, NullAdaptation  # noqa: E402
from jepa_agent.agents.base import BaseAgent, Context, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.agents.episode import BatchEpisode, EnvLike, run_episode  # noqa: E402
from jepa_agent.agents.planning_agent import PlannerAgent, PlannerLike  # noqa: E402
from jepa_agent.envs.core import Feedback  # noqa: E402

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


class PointEnv:
    """Batched point mass satisfying ``EnvLike``: state += env action (+ drift);
    success within SUCCESS_DIST of goal, INSTANTANEOUS — the episode owns
    stickiness. Steps incrementally and caches its last frame."""

    def __init__(self, init_states, goal_states, drift=0.0):
        self.state = np.asarray(init_states, dtype=np.float32)
        self.goal = np.asarray(goal_states, dtype=np.float32)
        self.drift = np.asarray(drift, dtype=np.float32)
        self._last = self._frame()

    def _frame(self):
        return {
            "visual": np.zeros((len(self.state), 1, 4, 4, 3), dtype=np.uint8),
            "proprio": self.state[:, None, :].copy(),
        }

    def step(self, env_actions: np.ndarray) -> Feedback:
        frames = [self._last]
        success = []
        for t in range(env_actions.shape[1]):
            self.state = self.state + env_actions[:, t] + self.drift
            frames.append(self._frame())
            success.append(np.linalg.norm(self.state - self.goal, axis=-1) < SUCCESS_DIST)
        obs = {key: np.concatenate([f[key] for f in frames], axis=1) for key in frames[0]}
        self._last = {key: val[:, -1:] for key, val in obs.items()}
        return Feedback(obs=obs, success=np.stack(success, axis=1))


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

    def on_feedback(self, feedback):
        self.feedbacks.append(feedback)
        return {"adapt_metric": float(len(self.feedbacks))}


def make_setup(**agent_kwargs):
    env = PointEnv([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]])
    agent = GreedyAgent(**agent_kwargs)
    return agent, env


def drive(agent, env, max_replans=MAX_REPLANS):
    return run_episode(
        agent,
        env,
        make_obs(env.state),
        ObsGoal(make_obs(env.goal)),
        SPEC,
        max_replans=max_replans,
    )


def test_episode_runs_until_all_done():
    agent, env = make_setup()
    episode = drive(agent, env)

    # sample 0 succeeds after 1 replan, sample 1 after 2
    assert episode.num_replans == 2
    assert episode.executed.shape == (2, 2, 2)
    assert np.array_equal(episode.fs_actions_to_success, [1.0, 2.0])  # derived from done flips
    assert np.array_equal(episode.env_steps_to_success, [1.0, 2.0])  # frameskip 1: same grain
    assert episode.done.all()
    # done rows are masked by the driver: sample 0's second action is the
    # env no-op (identity normalization: literal zero)
    assert torch.all(episode.executed[0, 1] == 0)
    assert not torch.all(episode.executed[1, 1] == 0)
    # observe step: the agent saw the env's feedback, not its own plan
    assert len(agent.seen_obs) == 2
    assert np.allclose(agent.seen_obs[1]["proprio"][1, -1], [0.6, 0.0])
    # per-replan logs, counted after recording
    assert [entry["replan"] for entry in episode.logs] == [1, 2]
    # obs buffer: one fs-stride frame per executed action, plus obs_0
    assert episode.observed["proprio"].shape == (2, 3, 2)
    assert np.allclose(episode.last_obs["proprio"][:, 0], env.state)


def test_empty_budget_returns_empty_episode():
    agent, env = make_setup()
    episode = drive(agent, env, max_replans=0)
    assert episode.num_replans == 0
    assert episode.executed.shape == (2, 0, 2)
    assert np.all(episode.fs_actions_to_success == np.inf)


def test_done_is_sticky_under_drift():
    # Sample 0 reaches the goal, then no-op padding + drift carries it OUT of
    # the success region: the env's instantaneous verdict flips back off, but
    # the episode's done must stay sticky and the metric frozen at first reach.
    env = PointEnv(
        [[0.9, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [5.0, 0.0]],
        drift=np.array([[0.05, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    agent = GreedyAgent()
    episode = drive(agent, env, max_replans=3)

    assert episode.done[0] and not episode.done[1]
    assert episode.fs_actions_to_success[0] == 1.0  # frozen at first reach
    # the env itself no longer considers sample 0 successful (it drifted out)
    assert np.linalg.norm(env.state[0] - env.goal[0]) >= SUCCESS_DIST


def test_adaptation_events_and_logs():
    adaptation = RecordingAdaptation()
    agent, env = make_setup(adaptation=adaptation)
    episode = drive(agent, env)

    assert adaptation.episodes == 1  # begin_episode at reset, once per episode
    assert len(adaptation.feedbacks) == 2  # on_feedback once per replan
    feedback0 = adaptation.feedbacks[0]
    assert isinstance(feedback0, Feedback)
    assert feedback0.executed is not None
    assert feedback0.executed.shape == (2, 1, 2)  # what actually ran, fs currency
    assert feedback0.obs["proprio"].shape[1] == 2  # n_taken_fs_actions * frameskip + 1 frames
    assert np.asarray(feedback0.success).ravel().tolist() == [True, False]  # per env step
    assert all("adapt_metric" in entry for entry in episode.logs)
    assert isinstance(adaptation, Adaptation)


def test_null_adaptation_is_default():
    agent, env = make_setup()
    assert isinstance(agent.adaptation, NullAdaptation)
    episode = drive(agent, env)
    assert list(episode.logs[0]) == ["replan", "t_act_s", "n_active"]  # no adaptation logs


def test_max_replans_is_the_drivers_budget():
    agent, env = make_setup()
    episode = drive(agent, env, max_replans=1)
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

    class StubEnv:
        def step(self, env_actions):
            t_env = env_actions.shape[1]
            proprio = np.arange(t_env + 1, dtype=np.float32).reshape(1, -1, 1)
            return Feedback(obs={"proprio": proprio}, success=np.zeros((1, t_env), dtype=bool))

    obs_0 = {"proprio": np.zeros((1, 1, 1), dtype=np.float32)}
    goal = ObsGoal({"proprio": np.ones((1, 1, 1), dtype=np.float32)})
    args = (StubAgent(n_taken_fs_actions=1), StubEnv(), obs_0, goal, spec)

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


def test_mid_block_success_attribution():
    """Success at the 1st env step of a 2-env-step fs action: the block still
    executes in full and the block-end metric matches legacy, while the exact
    reach step is recorded at env-step grain (plots stop there)."""
    spec = ActionSpaceSpec(
        frameskip=2,
        env_action_dim=1,
        action_mean=np.zeros(1, dtype=np.float32),
        action_std=np.ones(1, dtype=np.float32),
    )

    class ForwardAgent(BaseAgent):
        def act(self, episode):
            return torch.ones(1, self.n_taken_fs_actions, episode.spec.action_dim)

    class LineEnv:
        """state += 1 per env step; success once state >= 3."""

        def __init__(self):
            self.state = 0.0

        def step(self, env_actions):
            frames, success = [self.state], []
            for t in range(env_actions.shape[1]):
                self.state += float(env_actions[0, t, 0])
                frames.append(self.state)
                success.append(self.state >= 3.0)
            proprio = np.asarray(frames, dtype=np.float32).reshape(1, -1, 1)
            return Feedback(obs={"proprio": proprio}, success=np.asarray(success).reshape(1, -1))

    obs_0 = {"proprio": np.zeros((1, 1, 1), dtype=np.float32)}
    episode = run_episode(
        ForwardAgent(n_taken_fs_actions=1),
        LineEnv(),
        obs_0,
        ObsGoal({"proprio": np.full((1, 1, 1), 3.0, dtype=np.float32)}),
        spec,
        max_replans=4,
    )
    # reach at env step 3 = the 1st env step of fs action 2 (block 2 of 2-step blocks)
    assert np.array_equal(episode.env_steps_to_success, [3.0])
    assert np.array_equal(episode.fs_actions_to_success, [2.0])  # block-end attribution
    assert episode.num_fs_actions == 2  # the reach block executed in full
    assert episode.last_obs["proprio"][0, 0, 0] == 4.0  # block end, past the goal


def test_should_stop_self_terminates():
    class OneShot(GreedyAgent):
        def should_stop(self):
            return len(self.seen_obs) >= 1

    agent, env = OneShot(), PointEnv([[0.0, 0.0]], [[5.0, 0.0]])
    episode = drive(agent, env)
    assert episode.num_replans == 1


def test_history_conditioned_agent_sees_executed_ground_truth():
    class HistoryAgent(GreedyAgent):
        def __init__(self):
            super().__init__()
            self.seen_history = []

        def act(self, episode):
            self.seen_history.append(episode.executed.clone())
            return super().act(episode)

    agent, env = (
        HistoryAgent(),
        PointEnv([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]]),
    )
    episode = drive(agent, env)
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
    assert isinstance(PointEnv([[0.0, 0.0]], [[1.0, 0.0]]), EnvLike)
    assert isinstance(ScriptedContextPlanner(horizon_fs_actions=3), PlannerLike)


def test_planner_agent_warm_start_and_goals():
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1)

    with pytest.raises(TypeError, match="TextGoal"):
        agent.reset(TextGoal("push the block"))

    env = PointEnv([[0.0, 0.0]], [[1.2, 0.0]])
    episode = drive(agent, env)

    assert np.array_equal(episode.fs_actions_to_success, [2.0])
    # warm start: replan k+1 receives the unexecuted tail; step counter threads through
    assert [c["step"] for c in sub.calls] == [0, 1]
    assert sub.calls[0]["warm_start"] is None
    assert sub.calls[1]["warm_start"].shape == (1, 2, 2)
    # default n_context_fs_actions=0: single-frame contexts throughout
    assert [c["context_frames"] for c in sub.calls] == [1, 1]

    # reset clears the memo and counter
    agent.reset(ObsGoal(make_obs(env.goal)))
    fresh = BatchEpisode(env, make_obs([[0.0, 0.0]]), SPEC, budget_replans=1, n_taken_fs_actions=1)
    agent.act(fresh)
    assert sub.calls[2]["warm_start"] is None and sub.calls[2]["step"] == 0


def test_n_taken_fs_actions_must_be_positive():
    with pytest.raises(ValueError, match="must be >= 1"):
        PlannerAgent(ScriptedContextPlanner(horizon_fs_actions=3), n_taken_fs_actions=0)


def test_planner_agent_n_taken_fs_actions_must_fit_horizon():
    sub = ScriptedContextPlanner(horizon_fs_actions=3)
    with pytest.raises(ValueError, match="horizon"):
        PlannerAgent(sub, n_taken_fs_actions=4)


def test_context_from_episode_history_and_truncation():
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1, n_context_fs_actions=2)
    env = PointEnv([[0.0, 0.0]], [[1.5, 0.0]])
    episode = drive(agent, env)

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

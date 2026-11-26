"""Interface-level tests: the episode-driver contract, with dummy components."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.action_space import ActionSpaceSpec  # noqa: E402
from jepa_agent.agents.adaptation import Adaptation, NullAdaptation  # noqa: E402
from jepa_agent.agents.base import BaseAgent, Context, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.agents.episode import (  # noqa: E402
    BatchEpisode,
    EpisodeView,
    SuccessCheck,
    run_episode,
)
from jepa_agent.agents.planning_agent import PlannerAgent  # noqa: E402
from jepa_agent.envs.core import Feedback  # noqa: E402
from jepa_agent.envs.vector import VectorAgentEnv  # noqa: E402
from jepa_agent.planning.planners.base import BasePlanner  # noqa: E402

SUCCESS_DIST = 0.1
MAX_REPLANS = 8
ACTION_SPEC = ActionSpaceSpec(  # identity normalization at frameskip 1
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


class VectorStub(VectorAgentEnv):
    """A ``VectorAgentEnv`` whose subclasses supply only what the episode calls:
    ``step`` and ``evaluate``. Everything else is the eval layer's business."""

    @property
    def num_envs(self) -> int:
        return 1

    def reset(self, seeds, states, params=None):
        raise NotImplementedError

    def sample_random_start_state(self, seeds, params=None):
        raise NotImplementedError

    def sample_random_goal_state(self, seeds, start_states, params=None):
        raise NotImplementedError

    def sub_env(self, index):
        raise NotImplementedError

    def close(self) -> None:
        pass


class PointEnv(VectorStub):
    """Batched point mass: state += env action (+ drift); success within
    SUCCESS_DIST of the goal, INSTANTANEOUS — the episode owns stickiness and
    prepends the acted-on frame itself."""

    def __init__(self, init_states, goal_states, drift=0.0):
        self.state = np.asarray(init_states, dtype=np.float32)
        self.goal = np.asarray(goal_states, dtype=np.float32)
        self.drift = np.asarray(drift, dtype=np.float32)

    @property
    def num_envs(self) -> int:
        return len(self.state)

    def _frame(self):
        return {
            "visual": np.zeros((len(self.state), 1, 4, 4, 3), dtype=np.uint8),
            "proprio": self.state[:, None, :].copy(),
        }

    def step(self, env_actions):
        frames, states = [], []
        for t in range(env_actions.shape[1]):
            self.state = self.state + env_actions[:, t] + self.drift
            frames.append(self._frame())
            states.append(self.state.copy())
        obs = {key: np.concatenate([f[key] for f in frames], axis=1) for key in frames[0]}
        return obs, np.stack(states, axis=1)  # (B, T, ...), (B, T, 2)

    def evaluate(self, states, tasks):
        states = np.asarray(states)
        goal = np.asarray(tasks, dtype=np.float32).reshape(
            len(tasks), *([1] * (states.ndim - 2)), -1
        )
        return {"success": np.linalg.norm(states - goal, axis=-1) < SUCCESS_DIST}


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
        goal = self._goal[torch.as_tensor(episode.episode_idx)]  # per-episode agent state
        return torch.clamp(goal - cur, -0.6, 0.6).unsqueeze(1)


class RecordingAdaptation(Adaptation):
    def __init__(self):
        self.episodes = 0
        self.feedbacks = []

    def begin_episode(self):
        self.episodes += 1

    def on_feedback(self, feedback):
        self.feedbacks.append(feedback)
        return {"adapt_metric": float(len(self.feedbacks))}


def episodes_of(feedback):
    return feedback.episode_idx.tolist()


def executed_of(feedback):
    assert feedback.executed is not None
    return feedback.executed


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
        ACTION_SPEC,
        tasks=env.goal,
        max_replans=max_replans,
    )


def test_on_replan_sees_each_replan_after_it_is_logged():
    agent, env = make_setup()
    calls = []
    episode = run_episode(
        agent,
        env,
        make_obs(env.state),
        ObsGoal(make_obs(env.goal)),
        ACTION_SPEC,
        tasks=env.goal,
        max_replans=MAX_REPLANS,
        on_replan=lambda ep: calls.append((ep.num_replans, len(ep.logs))),
    )
    assert episode.num_replans >= 2
    assert calls == [(k, k) for k in range(1, episode.num_replans + 1)]


def test_episode_runs_until_all_done():
    agent, env = make_setup()
    episode = drive(agent, env)

    # sample 0 succeeds after 1 replan, sample 1 after 2
    assert episode.num_replans == 2
    assert episode.executed.shape == (2, 2, 2)
    assert np.array_equal(episode.fs_actions_to_success, [1.0, 2.0])  # derived from done flips
    assert np.array_equal(episode.env_steps_to_success, [1.0, 2.0])  # frameskip 1: same grain
    assert episode.done.all()
    # finished rows are never planned for: sample 0's second action is the
    # env no-op (identity normalization: literal zero) by construction
    assert torch.all(episode.executed[0, 1] == 0)
    assert not torch.all(episode.executed[1, 1] == 0)
    # observe step: the agent saw the env's feedback, not its own plan — and
    # at replan 1 only the live row (sample 1) was in view
    assert len(agent.seen_obs) == 2
    assert agent.seen_obs[0]["proprio"].shape[0] == 2
    assert agent.seen_obs[1]["proprio"].shape[0] == 1
    assert np.allclose(agent.seen_obs[1]["proprio"][0, -1], [0.6, 0.0])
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
    feedback0, feedback1 = adaptation.feedbacks
    assert isinstance(feedback0, Feedback)
    assert feedback0.executed is not None
    assert feedback0.executed.shape == (2, 1, 2)  # what actually ran, fs currency
    assert feedback0.obs["proprio"].shape[1] == 2  # n_taken_fs_actions * frameskip + 1 frames
    assert np.asarray(feedback0.success).ravel().tolist() == [True, False]  # per env step
    assert episodes_of(feedback0) == [0, 1]
    # replan 1: sample 0 is done -> the transition covers the live row only
    assert episodes_of(feedback1) == [1]
    assert executed_of(feedback1).shape == (1, 1, 2)
    assert feedback1.obs["proprio"].shape[0] == 1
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
    action_spec = ActionSpaceSpec(  # 1 replan = n_taken_fs_actions(1) * frameskip(2) = 2 env steps
        frameskip=2,
        env_action_dim=1,
        action_mean=np.zeros(1, dtype=np.float32),
        action_std=np.ones(1, dtype=np.float32),
    )

    class StubAgent(BaseAgent):
        def act(self, episode):
            return torch.zeros(1, self.n_taken_fs_actions, episode.action_spec.action_dim)

    class StubEnv(VectorStub):
        def step(self, env_actions):
            t_env = env_actions.shape[1]
            proprio = np.arange(1, t_env + 1, dtype=np.float32).reshape(1, -1, 1)
            return {"proprio": proprio}, np.zeros((1, t_env, 1))

        def evaluate(self, states, tasks):
            return {"success": np.zeros(np.asarray(states).shape[:-1], dtype=bool)}

    obs_0 = {"proprio": np.zeros((1, 1, 1), dtype=np.float32)}
    goal = ObsGoal({"proprio": np.ones((1, 1, 1), dtype=np.float32)})
    args = (StubAgent(n_taken_fs_actions=1), StubEnv(), obs_0, goal, action_spec)

    with pytest.raises(ValueError, match="max_replans or max_env_steps"):
        run_episode(*args, tasks=[None])  # no budget at all
    with pytest.raises(ValueError, match="whole number of replans"):
        run_episode(*args, tasks=[None], max_env_steps=3)
    with pytest.raises(ValueError, match="disagree"):
        run_episode(*args, tasks=[None], max_replans=2, max_env_steps=2)  # 2 env steps = 1 replan

    episode = run_episode(*args, tasks=[None], max_replans=1, max_env_steps=2)  # consistent pair
    assert episode.num_replans == 1
    # env-stride feedback (3 frames at frameskip 2) subsampled to fs stride
    assert episode.observed["proprio"].shape == (1, 2, 1)
    assert episode.last_obs["proprio"][0, 0, 0] == 2.0  # frame index 2 of the segment

    episode = run_episode(*args, tasks=[None], max_env_steps=4)
    assert episode.num_replans == 2

    # each side of the seam may be given nothing: no goal for the agent, no task for the env
    episode = run_episode(
        StubAgent(n_taken_fs_actions=1),
        StubEnv(),
        obs_0,
        None,
        action_spec,
        tasks=[None],
        max_replans=1,
    )
    assert episode.num_replans == 1


FS2_SPEC = ActionSpaceSpec(  # 1 fs action = 2 env steps of a 1-D action
    frameskip=2,
    env_action_dim=1,
    action_mean=np.zeros(1, dtype=np.float32),
    action_std=np.ones(1, dtype=np.float32),
)


class ForwardAgent(BaseAgent):
    def act(self, episode):
        return torch.ones(1, self.n_taken_fs_actions, episode.action_spec.action_dim)


class LineEnv(VectorStub):
    """state += action per env step; success while ``lo <= state <= hi``."""

    def __init__(self, lo, hi=np.inf):
        self.state = 0.0
        self.lo, self.hi = lo, hi

    def step(self, env_actions):
        frames = []
        for t in range(env_actions.shape[1]):
            self.state += float(env_actions[0, t, 0])
            frames.append(self.state)
        arr = np.asarray(frames, dtype=np.float32).reshape(1, -1, 1)
        return {"proprio": arr}, arr.astype(np.float64)

    def evaluate(self, states, tasks):
        s = np.asarray(states)[..., 0]
        return {"success": (s >= self.lo) & (s <= self.hi)}


def drive_line(env, max_replans=4, **kwargs):
    """The forward agent on ``env`` at frameskip 2: env steps 1, 2 | 3, 4 | ..."""
    return run_episode(
        ForwardAgent(n_taken_fs_actions=1),
        env,
        {"proprio": np.zeros((1, 1, 1), dtype=np.float32)},
        None,
        FS2_SPEC,
        tasks=[None],
        max_replans=max_replans,
        **kwargs,
    )


def test_block_end_is_the_default_and_judges_only_the_end_state():
    """The DINO-WM protocol: the executed actions run, then the state they end
    in is judged. A crossing at env step 3 that the block leaves again at step
    4 (block 2 of 2-step blocks) is not a success; the episode runs its
    budget out."""
    episode = drive_line(LineEnv(lo=2.5, hi=3.5))
    assert episode.success_check is SuccessCheck.BLOCK_END
    assert not episode.done[0]
    assert episode.num_replans == 4  # never done -> the budget ran out
    assert episode.fs_actions_to_success[0] == np.inf
    assert episode.env_steps_to_success[0] == np.inf
    # the same trajectory under the every-env-step protocol reaches at step 3
    episode = drive_line(LineEnv(lo=2.5, hi=3.5), success_check=SuccessCheck.EVERY_ENV_STEP)
    assert episode.done[0]
    assert np.array_equal(episode.env_steps_to_success, [3.0])
    assert np.array_equal(episode.fs_actions_to_success, [2.0])


def test_block_end_reach_lands_on_the_block_end():
    # success window holds exactly the end state of block 2 (state 4)
    episode = drive_line(LineEnv(lo=3.5, hi=4.5))
    assert episode.done[0]
    assert episode.num_replans == 2
    assert np.array_equal(episode.env_steps_to_success, [4.0])  # the block end
    assert np.array_equal(episode.fs_actions_to_success, [2.0])


def test_feedback_carries_the_env_verdicts_under_either_protocol():
    """``Feedback.success`` is the env's per-env-step verdict as evaluated; the
    protocol decides only what the episode's ``done`` counts."""
    env = LineEnv(lo=2.5, hi=3.5)
    obs_0 = {"proprio": np.zeros((1, 1, 1), dtype=np.float32)}
    episode = BatchEpisode(
        env, obs_0, FS2_SPEC, tasks=[None], budget_replans=2, n_taken_fs_actions=1
    )
    episode.step(torch.ones(1, 1, 2))
    feedback = episode.step(torch.ones(1, 1, 2))  # env steps 3 (in) and 4 (out)
    assert feedback.success.tolist() == [[True, False]]
    assert not episode.done[0]
    assert "block_end" in str(SuccessCheck.BLOCK_END)  # config spelling
    with pytest.raises(ValueError):
        BatchEpisode(
            env,
            obs_0,
            FS2_SPEC,
            tasks=[None],
            budget_replans=1,
            n_taken_fs_actions=1,
            success_check="mid_block",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(2.5, 3.5), (3.5, 4.5), (3.0, np.inf), (0.5, 1.5), (100.0, np.inf)],
    ids=["mid-block only", "block end only", "mid-block and on", "first step only", "never"],
)
def test_any_env_step_success_of_a_block_end_run_is_the_every_env_step_result(lo, hi):
    """One ``block_end`` run answers both protocols: its any-env-step verdict
    and reach step equal what an ``every_env_step`` run of the same trajectory
    reports, and the block-end verdict never succeeds where that one fails."""
    block_end = drive_line(LineEnv(lo=lo, hi=hi))
    every_step = drive_line(LineEnv(lo=lo, hi=hi), success_check=SuccessCheck.EVERY_ENV_STEP)
    assert np.array_equal(block_end.success_any_env_step, every_step.done)
    assert np.array_equal(
        block_end.env_steps_to_success_any_env_step, every_step.env_steps_to_success
    )
    assert not (block_end.done & ~block_end.success_any_env_step).any()
    assert (block_end.env_steps_to_success_any_env_step <= block_end.env_steps_to_success).all()
    # under every_env_step the two verdicts are one
    assert np.array_equal(every_step.success_any_env_step, every_step.done)
    assert np.array_equal(
        every_step.env_steps_to_success_any_env_step, every_step.env_steps_to_success
    )


def test_any_env_step_reach_is_sticky_at_its_first_step():
    # in at env step 3, out at 4, never in again: the budget runs out under block_end
    episode = drive_line(LineEnv(lo=2.5, hi=3.5))
    assert episode.num_replans == 4 and not episode.done[0]
    assert episode.success_any_env_step[0]
    assert np.array_equal(episode.env_steps_to_success_any_env_step, [3.0])


def test_mid_block_success_attribution_under_every_env_step():
    """Every-env-step protocol: success at the 1st env step of a 2-env-step fs
    action still executes the block in full and the block-end metric matches
    legacy, while the exact reach step is recorded at env-step grain (plots
    stop there)."""
    episode = drive_line(LineEnv(lo=3.0), success_check=SuccessCheck.EVERY_ENV_STEP)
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
    # the second act sees replan 0's block as EXECUTED, for the live row (sample 1)
    assert agent.seen_history[0].shape == (2, 0, 2)
    assert torch.equal(agent.seen_history[1], episode.executed[1:, :1])


class ScriptedContextPlanner(BasePlanner):
    """Scripted planner: straight at the goal in the first planned action, at
    most ``max_step`` per axis. Records every call."""

    def __init__(self, horizon_fs_actions, max_step=10.0, objective_fn=None):
        super().__init__(
            ph.LinearWorldModel(), objective_fn, ph.make_preprocessor(), ph.make_action_spec()
        )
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
                "goal_rows": np.asarray(goal.obs["proprio"]).shape[0],
            }
        )
        cur = torch.as_tensor(np.asarray(context.obs["proprio"]), dtype=torch.float32)[:, -1]
        goal_p = torch.as_tensor(np.asarray(goal.obs["proprio"]), dtype=torch.float32)[:, -1]
        first = torch.clamp(goal_p - cur, -self.max_step, self.max_step)
        acts = torch.zeros(cur.shape[0], self.horizon_fs_actions, cur.shape[-1])
        acts[:, 0, :] = first
        return acts, np.full(cur.shape[0], np.inf)


def test_types_conform():
    assert isinstance(PointEnv([[0.0, 0.0]], [[1.0, 0.0]]), VectorAgentEnv)
    assert isinstance(ScriptedContextPlanner(horizon_fs_actions=3), BasePlanner)
    env = PointEnv([[0.0, 0.0]], [[1.0, 0.0]])
    episode = BatchEpisode(
        env,
        make_obs(env.state),
        ACTION_SPEC,
        tasks=env.goal,
        budget_replans=1,
        n_taken_fs_actions=1,
    )
    assert isinstance(episode.active, EpisodeView) and isinstance(episode.view, EpisodeView)
    assert episode.view.episode_idx.tolist() == [0]


def test_active_view_shrinks_and_step_scatters_noop():
    env = PointEnv([[0.7, 0.0], [0.0, 0.0], [0.9, 0.0]], [[1.0, 0.0], [1.2, 0.0], [1.0, 0.0]])
    episode = BatchEpisode(
        env,
        make_obs(env.state),
        ACTION_SPEC,
        tasks=env.goal,
        budget_replans=3,
        n_taken_fs_actions=1,
    )
    assert episode.active.episode_idx.tolist() == [0, 1, 2] and episode.batch_size == 3
    # rows 0 and 2 reach the goal in one step; row 1 does not
    feedback = episode.step(torch.tensor([[[0.3, 0.0]], [[0.6, 0.0]], [[0.1, 0.0]]]))
    assert episode.done.tolist() == [True, False, True]
    assert episodes_of(feedback) == [0, 1, 2]
    view = episode.active
    assert isinstance(view, EpisodeView) and view.episode_idx.tolist() == [1]
    assert view.last_obs["proprio"].shape == (1, 1, 2)
    assert view.executed.shape == (1, 1, 2) and view.num_fs_actions == 1
    # planning only the live row: the block still covers the full batch, done
    # rows holding the env no-op, and the env steps all rows in lockstep
    feedback = episode.step(torch.tensor([[[0.6, 0.0]]]))  # (1, n, d) for episode_idx=[1]
    assert episodes_of(feedback) == [1] and executed_of(feedback).shape == (1, 1, 2)
    assert torch.all(episode.executed[0, 1] == 0) and torch.all(episode.executed[2, 1] == 0)
    assert torch.allclose(episode.executed[1, 1], torch.tensor([0.6, 0.0]))
    assert episode.observed["proprio"].shape == (3, 3, 2)  # every row recorded every block


def test_step_over_all_rows_masks_done_rows():
    """Addressing the full batch (legacy full-batch planning) still never
    executes a planned action on a finished row."""
    env = PointEnv([[0.9, 0.0], [0.0, 0.0]], [[1.0, 0.0], [5.0, 0.0]])
    episode = BatchEpisode(
        env,
        make_obs(env.state),
        ACTION_SPEC,
        tasks=env.goal,
        budget_replans=2,
        n_taken_fs_actions=1,
    )
    episode.step(torch.tensor([[[0.1, 0.0]], [[0.5, 0.0]]]))
    assert episode.done.tolist() == [True, False]
    with pytest.raises(ValueError, match="were addressed"):
        episode.step(torch.ones(2, 1, 2))  # 2 episodes given, 1 live one implied
    feedback = episode.step(torch.ones(2, 1, 2), episode_idx=episode.episode_idx)
    assert episodes_of(feedback) == [1]  # the done row fell back to the no-op
    assert torch.all(episode.executed[0, 1] == 0) and torch.all(episode.executed[1, 1] == 1)


def test_planner_memo_follows_the_live_rows():
    """With two rows finishing at different times, each replan's warm start is
    the previous plan's unexecuted tail FOR THE ROWS IN VIEW."""
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1)
    env = PointEnv([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]])
    episode = drive(agent, env)
    assert np.array_equal(episode.fs_actions_to_success, [1.0, 2.0])
    assert sub.calls[0]["warm_start"] is None
    # replan 1 plans row 1 only, warm-started from ITS tail of the replan-0 plan
    assert sub.calls[1]["warm_start"].shape == (1, 2, 2)
    assert sub.calls[1]["context_frames"] == 1
    assert sub.calls[1]["goal_rows"] == 1  # the goal was selected down to the live row
    assert agent._memo is not None and agent._memo.shape[0] == 2  # memo kept for the full batch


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

    # a planner-backed agent needs a target: no goal is a TypeError like any other format
    with pytest.raises(TypeError, match="got no goal"):
        agent.reset(None)
    # reset clears the memo and counter
    agent.reset(ObsGoal(make_obs(env.goal)))
    fresh = BatchEpisode(
        env,
        make_obs([[0.0, 0.0]]),
        ACTION_SPEC,
        tasks=env.goal,
        budget_replans=1,
        n_taken_fs_actions=1,
    )
    agent.act(fresh.view)
    assert sub.calls[2]["warm_start"] is None and sub.calls[2]["step"] == 0


def test_n_taken_fs_actions_must_be_positive():
    with pytest.raises(ValueError, match="must be >= 1"):
        PlannerAgent(ScriptedContextPlanner(horizon_fs_actions=3), n_taken_fs_actions=0)


def test_planner_agent_n_taken_fs_actions_must_fit_horizon():
    sub = ScriptedContextPlanner(horizon_fs_actions=3)
    with pytest.raises(ValueError, match="horizon"):
        PlannerAgent(sub, n_taken_fs_actions=4)


def test_context_from_view_history_and_truncation():
    sub = ScriptedContextPlanner(horizon_fs_actions=3, max_step=0.6)
    agent = PlannerAgent(sub, n_taken_fs_actions=1, n_context_fs_actions=2)
    env = PointEnv([[0.0, 0.0]], [[1.5, 0.0]])
    episode = drive(agent, env)

    # truncated at the episode start, then growing up to k+1 frames / k actions
    assert [c["context_frames"] for c in sub.calls] == [1, 2, 3]
    assert [c["context_actions"] for c in sub.calls] == [0, 1, 2]

    # the builder returns the observed/executed tails
    context = Context.from_view(episode.view, 2)
    assert np.array_equal(context.obs["proprio"], episode.observed["proprio"][:, -3:])
    assert torch.equal(context.actions, episode.executed[:, -2:])
    single = Context.from_view(episode.view, 0)
    assert np.array_equal(single.obs["proprio"], episode.last_obs["proprio"])
    assert single.actions.shape == (1, 0, 2)

"""Interface-level tests: the rollout loop's contract, with dummy components."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.adaptation import Adaptation, NullAdaptation  # noqa: E402
from jepa_agent.agents.base import BaseAgent, ObsGoal, TextGoal  # noqa: E402
from jepa_agent.agents.executor import Executor, Feedback  # noqa: E402
from jepa_agent.agents.planner import PlannerAgent  # noqa: E402

SUCCESS_DIST = 0.1


def make_obs(positions):
    positions = np.asarray(positions, dtype=np.float32)
    b = positions.shape[0]
    return {
        "visual": np.zeros((b, 1, 4, 4, 3), dtype=np.uint8),
        "proprio": positions[:, None, :],
    }


class PointExecutor:
    """Point-mass execution: state += action; success within SUCCESS_DIST of goal.

    Masks already-done rows to the zero action, like a real executor.
    """

    frameskip = 1
    action_dim = 2

    def __init__(self, init_states, goal_states):
        self.state = np.asarray(init_states, dtype=np.float32)
        self.goal = np.asarray(goal_states, dtype=np.float32)
        self._done = np.zeros(len(self.state), dtype=bool)
        self._action_len = np.full(len(self.state), np.inf)
        self._step = 0
        self.executed: list = []

    def execute(self, chunk) -> Feedback:
        chunk = chunk.detach().clone()
        chunk[torch.as_tensor(self._done)] = 0.0
        self.executed.append(chunk)
        frames = [make_obs(self.state)["proprio"]]
        for t in range(chunk.shape[1]):
            self.state = self.state + chunk[:, t].numpy()
            frames.append(self.state[:, None, :].copy())
        newly_done = (np.linalg.norm(self.state - self.goal, axis=-1) < SUCCESS_DIST) & ~self._done
        self._action_len[newly_done] = (self._step + 1) * chunk.shape[1]
        self._done |= newly_done
        proprio = np.concatenate(frames, axis=1)
        obs = {
            "visual": np.zeros((*proprio.shape[:2], 4, 4, 3), dtype=np.uint8),
            "proprio": proprio,
        }
        feedback = Feedback(obs=obs, actions=chunk, done=self._done.copy(), step=self._step)
        self._step += 1
        return feedback

    def finished(self) -> bool:
        return bool(np.all(self._done))

    def action_len(self) -> np.ndarray:
        return self._action_len


class GreedyAgent(BaseAgent):
    """Steps straight at the goal, at most 0.6 per axis. Records observed obs."""

    def __init__(self, **kwargs):
        super().__init__(chunk_len=1, **kwargs)
        self.seen_obs = []

    def reset(self, goal):
        if not isinstance(goal, ObsGoal):
            raise TypeError(type(goal).__name__)
        self._goal = torch.as_tensor(goal.obs["proprio"][:, -1])
        super().reset(goal)

    def act(self, obs):
        self.seen_obs.append(obs)
        cur = torch.as_tensor(obs["proprio"][:, -1])
        return torch.clamp(self._goal - cur, -0.6, 0.6).unsqueeze(1)


class RecordingAdaptation:
    def __init__(self):
        self.episodes = 0
        self.feedbacks = []

    def begin_episode(self):
        self.episodes += 1

    def on_feedback(self, chunk, feedback):
        self.feedbacks.append((chunk.clone(), feedback))
        return {"adapt_metric": float(feedback.step)}


def make_setup(**agent_kwargs):
    executor = PointExecutor([[0.7, 0.0], [0.0, 0.0]], [[1.0, 0.0], [1.2, 0.0]])
    agent = GreedyAgent(**agent_kwargs)
    return agent, executor


def test_rollout_runs_until_all_done():
    agent, executor = make_setup()
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))

    # sample 0 succeeds after 1 chunk, sample 1 after 2
    assert result.actions.shape == (2, 2, 2)
    assert np.array_equal(result.action_len, [1.0, 2.0])
    assert executor.finished()
    # done rows are masked by the executor: sample 0's second action is zero
    assert torch.all(result.actions[0, 1] == 0)
    assert not torch.all(result.actions[1, 1] == 0)
    # observe step: the agent saw the executor's feedback, not its own plan
    assert len(agent.seen_obs) == 2
    assert np.allclose(agent.seen_obs[1]["proprio"][1, -1], [0.6, 0.0])
    # per-chunk logs, 1-based steps
    assert [entry["step"] for entry in result.logs] == [1, 2]


def test_adaptation_events_and_logs():
    adaptation = RecordingAdaptation()
    agent, executor = make_setup(adaptation=adaptation)
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))

    assert adaptation.episodes == 1  # begin_episode at reset, once per rollout
    assert len(adaptation.feedbacks) == 2  # on_feedback once per executed chunk
    _chunk0, feedback0 = adaptation.feedbacks[0]
    assert isinstance(feedback0, Feedback)
    assert feedback0.obs["proprio"].shape[1] == 2  # chunk_len * frameskip + 1 frames
    assert feedback0.done.tolist() == [True, False]
    assert all("adapt_metric" in entry for entry in result.logs)
    assert isinstance(adaptation, Adaptation)


def test_null_adaptation_is_default():
    agent, executor = make_setup()
    assert isinstance(agent.adaptation, NullAdaptation)
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))
    assert list(result.logs[0]) == ["step"]  # no adaptation logs


def test_max_chunks_bounds_the_loop():
    agent, executor = make_setup(max_chunks=1)
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))
    assert result.actions.shape == (2, 1, 2)
    assert result.action_len[0] == 1.0 and result.action_len[1] == np.inf


def test_should_stop_self_terminates():
    class OneShot(GreedyAgent):
        def should_stop(self):
            return len(self.seen_obs) >= 1

    agent, executor = OneShot(), PointExecutor([[0.0, 0.0]], [[5.0, 0.0]])
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))
    assert result.actions.shape == (1, 1, 2)


def test_executor_protocol_conformance():
    assert isinstance(PointExecutor([[0.0, 0.0]], [[1.0, 0.0]]), Executor)


def test_planner_agent_warm_start_and_goals():
    sub = ph.ScriptedSubPlanner(horizon=3, max_step=0.6, wm=ph.LinearWorldModel())
    agent = PlannerAgent(sub, chunk_len=1)

    with pytest.raises(TypeError, match="TextGoal"):
        agent.reset(TextGoal("push the block"))

    executor = PointExecutor([[0.0, 0.0]], [[1.2, 0.0]])
    result = agent.rollout(executor, make_obs(executor.state), ObsGoal(make_obs(executor.goal)))

    assert np.array_equal(result.action_len, [2.0])
    # warm start: replan k+1 receives the unexecuted tail; step counter threads through
    assert [c["step"] for c in sub.calls] == [0, 1]
    assert sub.calls[0]["warm_start"] is None
    assert sub.calls[1]["warm_start"].shape == (1, 2, 2)

    # reset clears the memo and counter
    agent.reset(ObsGoal(make_obs(executor.goal)))
    agent.act(make_obs([[0.0, 0.0]]))
    assert sub.calls[2]["warm_start"] is None and sub.calls[2]["step"] == 0


def test_planner_agent_chunk_len_must_fit_horizon():
    sub = ph.ScriptedSubPlanner(horizon=3, wm=ph.LinearWorldModel())
    with pytest.raises(ValueError, match="horizon"):
        PlannerAgent(sub, chunk_len=4)

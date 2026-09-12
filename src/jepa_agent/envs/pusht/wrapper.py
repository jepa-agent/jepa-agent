"""Push-T / Push-Obj as an :class:`~jepa_agent.envs.core.AgentEnv`."""

from enum import Enum
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pusht.env import PushTEnv
from jepa_agent.modalities import Modality


class _Default(Enum):
    CONSTRUCTOR = "constructor"


class PushTAgentEnv(AgentEnv):
    """PushT with the planner-facing interface.

    The block geometry (``shape``: T/I/L/Z/square/small_tee/+) and the block,
    agent, and goal colors are constructor kwargs; :meth:`reset` may override any
    of them for one episode. Visual *corruption* is not applied
    here — it is a sensor-level transform installed by ``make_env`` as a wrapper.

    The gymnasium-style sim is COMPOSED at ``.sim``, never inherited: the
    block-wise ``step`` here and the sim's single-action gym ``step`` never
    share a class, so there is no MRO to pin. The async vectorizer reads the
    sim's spaces through :attr:`observation_space` / :attr:`action_space`.
    """

    def __init__(
        self,
        with_velocity: bool = True,
        with_target: bool = True,
        render_size: int = 224,
        shape: str = "T",
        color: str = "LightSlateGray",
        agent_color: str = "RoyalBlue",
        goal_color: str | None = None,
    ) -> None:
        #: the env's setting; a reset may override any of them for one episode
        self._knobs: dict[str, Any] = dict(
            shape=shape, color=color, agent_color=agent_color, goal_color=goal_color
        )
        self.sim = PushTEnv(
            with_velocity=with_velocity,
            with_target=with_target,
            render_size=render_size,
            shape=shape,
            color=color,
            agent_color=agent_color,
            goal_color=goal_color,
        )
        assert self.sim.action_space.shape is not None
        self.action_dim = self.sim.action_space.shape[0]

    @property
    def observation_space(self):
        return self.sim.observation_space

    @property
    def action_space(self):
        return self.sim.action_space

    def close(self) -> None:
        self.sim.close()

    def _draw_state(self, rs: np.random.RandomState) -> np.ndarray:
        """One state from the sim's legacy reset distribution (the same draws
        ``PushTEnv.reset`` makes when no state is given)."""
        state = [
            rs.randint(50, 450),
            rs.randint(50, 450),
            rs.randint(100, 400),
            rs.randint(100, 400),
            rs.randn() * 2 * np.pi - np.pi,
        ]
        if self.sim.with_velocity:
            state += [0, 0]  # agent velocities default 0
        return np.array(state)

    def sample_random_start_state(self, seed: int, **params: Any) -> np.ndarray:
        """The first draw of ``RandomState(seed)``: the sim's own random start."""
        self._episode_knobs(**params)
        return self._draw_state(np.random.RandomState(seed))

    def sample_random_goal_state(
        self, seed: int, start_state: np.ndarray, **params: Any
    ) -> np.ndarray:
        """An independent random pose — the second draw of the same stream, so the
        (start, goal) pair for a seed is the legacy pair."""
        self._episode_knobs(**params)
        rs = np.random.RandomState(seed)
        self._draw_state(rs)  # the start's draw
        return self._draw_state(rs)

    def evaluate(self, state: np.ndarray, goal: Any) -> EvalResult:
        """``goal`` is the goal state. State layout: [agent_x, agent_y, block_x,
        block_y, angle, (vel_x, vel_y)]."""
        if goal is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal_state = np.asarray(goal, dtype=np.float64)
        cur_state = np.asarray(state, dtype=np.float64)
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        # Shortest arc between the two angles, normalizing the raw difference to
        # [-pi, pi) first. Only random goals need this: task_source=random_state
        # draws unwrapped goal angles (randn()*2pi - pi), and the bare
        # min(d, 2pi - d) previously went negative for d > 2pi, silently passing
        # the orientation check (inherited from upstream dino_wm). Goals were
        # previously always sampled from the dataset, whose stored angles are
        # wrapped to [0, 2pi), so the bug was never exposed.
        angle_diff = np.abs((goal_state[4] - cur_state[4] + np.pi) % (2 * np.pi) - np.pi)
        success = bool(pos_diff < 20 and angle_diff < np.pi / 9)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _episode_knobs(
        self,
        *,
        shape: str | None = None,
        color: str | None = None,
        agent_color: str | None = None,
        goal_color: str | _Default | None = _Default.CONSTRUCTOR,
    ) -> dict[str, Any]:
        given = dict(shape=shape, color=color, agent_color=agent_color)
        knobs = self._knobs | {key: val for key, val in given.items() if val is not None}
        if goal_color is not _Default.CONSTRUCTOR:
            knobs["goal_color"] = goal_color
        return knobs

    def reset(
        self,
        seed: int,
        state: np.ndarray,
        *,
        shape: str | None = None,
        color: str | None = None,
        agent_color: str | None = None,
        goal_color: str | _Default | None = _Default.CONSTRUCTOR,
    ) -> tuple[ObsDict, np.ndarray]:
        """Per-episode knobs (a dataset trajectory's block shape, an eval-time
        color override) apply to this episode only; a knob left out reverts to
        the constructor value."""
        knobs = self._episode_knobs(
            shape=shape, color=color, agent_color=agent_color, goal_color=goal_color
        )
        self.sim.shape = knobs["shape"]
        self.sim.color = knobs["color"]
        self.sim.agent_color = knobs["agent_color"]
        self.sim.goal_color_override = knobs["goal_color"]
        self.sim.seed(seed)
        self.sim.reset_to_state = state
        obs, info = self.sim.reset()
        return {Modality(key): value for key, value in obs.items()}, info["state"]

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in actions:
            obs, _reward, _terminated, _truncated, info = self.sim.step(action)
            obses.append({Modality(key): value for key, value in obs.items()})
            states.append(np.asarray(info["state"]))
        return stack_obs_dicts(obses), np.stack(states)

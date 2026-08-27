"""Push-T / Push-Obj as an :class:`~jepa_agent.envs.core.AgentEnv`."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pusht.env import PushTEnv
from jepa_agent.envs.shifts import ShiftSpec


class PushTAgentEnv(BaseEnvWrapper):
    """PushT with the planner-facing interface and shift support.

    Shape shifts pick the block geometry (T/I/L/Z/square/small_tee/+); visual
    shifts recolor block/agent/goal. Visual *corruption* is not applied here —
    it is a sensor-level transform installed by ``make_env`` as a wrapper.

    The gymnasium-style sim is COMPOSED at ``.sim``, never inherited: the
    episode-facing ``step`` (Feedback semantics) and the sim's single-action
    gym ``step`` never share a class, so there is no MRO to pin. The async
    vectorizer reads the sim's spaces through :attr:`observation_space` /
    :attr:`action_space`.
    """

    SUPPORTED_SHIFT_AXES = frozenset({"shape", "visual"})

    def __init__(
        self,
        shift: ShiftSpec | None = None,
        with_velocity: bool = True,
        with_target: bool = True,
        render_size: int = 224,
    ) -> None:
        super().__init__(shift=shift)

        shape = "T"
        color = "LightSlateGray"
        agent_color = "RoyalBlue"
        goal_color: str | None = None
        if self.shift.shape is not None:
            shape = self.shift.shape.shape
        if self.shift.visual is not None:
            color = self.shift.visual.color or color
            agent_color = self.shift.visual.agent_color or agent_color
            goal_color = self.shift.visual.goal_color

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

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rs = np.random.RandomState(seed)

        def generate_state() -> np.ndarray:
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

        return generate_state(), generate_state()

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        """Per-sample overrides from goal-source data; applied at the next reset."""
        if "shape" in env_info:
            self.sim.shape = env_info["shape"]
        if "color" in env_info:
            self.sim.color = env_info["color"]
        if "agent_color" in env_info:
            self.sim.agent_color = env_info["agent_color"]
        if "goal_color" in env_info:
            self.sim.goal_color_override = env_info["goal_color"]

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """State layout: [agent_x, agent_y, block_x, block_y, angle, (vel_x, vel_y)]."""
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        # Shortest arc between the two angles, normalizing the raw difference to
        # [-pi, pi) first. Only random goals need this: goal_source=random_state
        # draws unwrapped goal angles (randn()*2pi - pi), and the bare
        # min(d, 2pi - d) previously went negative for d > 2pi, silently passing
        # the orientation check (inherited from upstream dino_wm). Goals were
        # previously always sampled from the dataset, whose stored angles are
        # wrapped to [0, 2pi), so the bug was never exposed.
        angle_diff = np.abs((goal_state[4] - cur_state[4] + np.pi) % (2 * np.pi) - np.pi)
        success = bool(pos_diff < 20 and angle_diff < np.pi / 9)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.sim.seed(seed)
        self.sim.reset_to_state = init_state
        obs, info = self.sim.reset()
        return obs, info["state"]

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        obses, rewards, dones, infos = [], [], [], []
        for action in actions:
            obs, reward, terminated, truncated, info = self.sim.step(action)
            obses.append(obs)
            rewards.append(reward)
            dones.append(terminated or truncated)
            infos.append(info)
        stacked_infos = {
            key: np.stack([np.asarray(info[key]) for info in infos]) for key in infos[0]
        }
        return stack_obs_dicts(obses), np.stack(rewards), np.stack(dones), stacked_infos

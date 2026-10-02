"""Push-T / Push-Obj as an :class:`~jepa_agent.envs.core.AgentEnv`."""

from functools import cache
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.pusht.env import PushTEnv

#: ``measure``'s contact test: the agent centre within the agent radius plus this
#: many pixels of the block's polygons. pymunk's collision slop keeps touching
#: bodies a fraction of a pixel apart, so an exact test would miss real contact.
CONTACT_TOL = 1.0


def _point_polygon_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each ``(n, 2)`` point to a convex polygon; 0 inside it."""
    ab = np.roll(poly, -1, axis=0) - poly  # (k, 2) edges
    ap = points[:, None, :] - poly[None]  # (n, k, 2)
    t = np.clip((ap * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    nearest = poly[None] + t[..., None] * ab[None]
    edge_dist = np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)
    cross = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]
    inside = (cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)
    return np.where(inside, 0.0, edge_dist)


@cache
def block_geometry(shape: str) -> tuple[tuple[np.ndarray, ...], float]:
    """The block's convex pieces in body coordinates and the agent radius, read
    once per shape from the sim's own pymunk bodies (they exist from the first
    reset on), so the contact test and the physics never disagree."""
    sim = PushTEnv(shape=shape)
    sim.reset(seed=0)
    pieces = tuple(
        np.array([tuple(v) for v in s.get_vertices()], dtype=np.float64) for s in sim.block.shapes
    )
    radius = float(next(iter(sim.agent.shapes)).radius)
    sim.close()
    return pieces, radius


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

    def sample_random_start_state(self, seed: int, **knobs: Any) -> np.ndarray:
        """The first draw of ``RandomState(seed)``: the sim's own random start.
        The reset knobs (shape, colors) do not change the distribution."""
        del knobs
        return self._draw_state(np.random.RandomState(seed))

    def sample_random_goal_state(
        self, seed: int, start_state: np.ndarray, **knobs: Any
    ) -> np.ndarray:
        """An independent random pose — the second draw of the same stream, so the
        (start, goal) pair for a seed is the legacy pair."""
        del knobs
        rs = np.random.RandomState(seed)
        self._draw_state(rs)  # the start's draw
        return self._draw_state(rs)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        """``task`` is the goal state. State layout: [agent_x, agent_y, block_x,
        block_y, angle, (vel_x, vel_y)]."""
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal_state = np.asarray(task, dtype=np.float64)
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

    def measure(self, state: np.ndarray, task: Any) -> dict[str, np.ndarray]:
        """``goal_distance``: the agent-plus-block position gap ``evaluate``
        thresholds at 20 px; ``block_distance`` and ``block_rotation``: the
        block's translation and shorter-arc rotation to the goal pose;
        ``contact``: 1.0 where the agent disc touches the block of the episode's
        shape, the one the last :meth:`reset` set (task sources reset to a
        segment's params before measuring), else the constructor's. ``(*, S)``
        states and a goal state in, ``(*)`` arrays out, in pixels and radians."""
        if task is None:
            raise TypeError(f"{type(self).__name__}.measure() judges a goal state; got None")
        goal = np.asarray(task, dtype=np.float64)
        cur = np.asarray(state, dtype=np.float64)
        lead = cur.shape[:-1]
        flat = cur.reshape(-1, cur.shape[-1])
        pieces, radius = block_geometry(self.sim.shape)
        agent, block, angle = flat[:, :2], flat[:, 2:4], flat[:, 4]
        c, s = np.cos(angle), np.sin(angle)
        rel = agent - block  # the agent centre in the block's body frame
        local = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=-1)
        gap = np.full(len(flat), np.inf)
        for poly in pieces:
            gap = np.minimum(gap, _point_polygon_distance(local, poly))
        return {
            "goal_distance": np.linalg.norm(goal[..., :4] - cur[..., :4], axis=-1),
            "block_distance": np.linalg.norm(goal[..., 2:4] - cur[..., 2:4], axis=-1),
            "block_rotation": np.abs((goal[..., 4] - cur[..., 4] + np.pi) % (2 * np.pi) - np.pi),
            "contact": (gap <= radius + CONTACT_TOL).astype(np.float64).reshape(lead),
        }

    def reset(
        self,
        seed: int,
        state: np.ndarray,
        *,
        shape: str | None = None,
        color: str | None = None,
        agent_color: str | None = None,
        goal_color: str | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        """Per-episode knobs (a dataset trajectory's block shape, an eval-time
        color override) apply to this episode only; a knob left out reverts to
        the constructor value."""
        given = dict(shape=shape, color=color, agent_color=agent_color, goal_color=goal_color)
        knobs = self._knobs | {key: val for key, val in given.items() if val is not None}
        self.sim.shape = knobs["shape"]
        self.sim.color = knobs["color"]
        self.sim.agent_color = knobs["agent_color"]
        self.sim.goal_color_override = knobs["goal_color"]
        self.sim.seed(seed)
        self.sim.reset_to_state = state
        obs, info = self.sim.reset()
        return obs, info["state"]

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in actions:
            obs, _reward, _terminated, _truncated, info = self.sim.step(action)
            obses.append(obs)
            states.append(np.asarray(info["state"]))
        return stack_obs_dicts(obses), np.stack(states)

"""The rope env as an RL problem: observations, reward, episode boundaries.

Kept separate from the algorithm so the MDP definition is reviewable on its own —
reward shaping is where a "baseline" quietly becomes a different task.

Episodes are **fixed-horizon and synchronous**: every environment resets together
every ``horizon`` pushes. The alternative (per-env auto-reset) would mean
restoring a subset of worlds, and ``RopeScene.reset`` re-homes every arm and
clears the solver history for the whole model, so a partial reset would perturb
the envs that were meant to keep running. Fixed horizons cost PPO nothing.

Actions are the env's own 4-D push primitive, so the policy chooses exactly what
the planner chooses. Note this sidesteps a failure mode that afflicts *random*
rollouts: ``sample_push_action`` falls back to a degenerate full-width sweep when
the rope has been pushed somewhere it cannot be approached, which happens on
20-35% of random pushes. A policy emits 4 numbers in the workspace box and never
consults that sampler, so it has no fallback branch to fall into — the rope being
pushed out of reach is a difficulty for it, not a mechanism.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from jepa_agent.envs.rope import state as rope_state
from jepa_agent.envs.rope.config import START_CLEARANCE, WORKSPACE_X, WORKSPACE_Y
from jepa_agent.envs.rope.vector import RopeVectorAgentEnv

WORKSPACE_CENTRE = np.array(
    [0.5 * (WORKSPACE_X[0] + WORKSPACE_X[1]), 0.5 * (WORKSPACE_Y[0] + WORKSPACE_Y[1])]
)
WORKSPACE_HALF = np.array(
    [0.5 * (WORKSPACE_X[1] - WORKSPACE_X[0]), 0.5 * (WORKSPACE_Y[1] - WORKSPACE_Y[0])]
)


@dataclass(frozen=True)
class RopeTaskConfig:
    """The MDP's knobs. Reward scale is in rope-lengths, so it is unit-free."""

    horizon: int = 20
    """Pushes per episode. DINO-WM's rope task uses 20; keeping it makes the
    baseline's episode budget comparable to the planner's."""
    success_bonus: float = 1.0
    """One-off reward the first time an episode is within the success threshold."""
    reward_scale: float = 1.0
    """Multiplies the shaping term (Chamfer improvement in rope-lengths)."""


class RopeGoalTask:
    """Fixed-horizon goal reaching over :class:`RopeVectorAgentEnv`.

    Observation (per env, all in normalised workspace coordinates): the rope's
    ``(x, y)`` cloud, the goal's, and their difference. The rope is planar under
    the default ``xpbd_chain``, and segment orientation is implied by the
    positions, so ``z`` and the quaternions carry nothing the policy needs.

    Reward is **potential-based**: the Chamfer distance closed by this push,
    measured in rope-lengths, plus a one-off bonus when the goal is first reached.
    Shaping this way rather than paying ``-chamfer`` every step keeps the return
    bounded and leaves the optimal policy unchanged.
    """

    def __init__(
        self,
        env: RopeVectorAgentEnv,
        cfg: RopeTaskConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.env = env
        self.cfg = cfg or RopeTaskConfig()
        self.num_envs = env.num_envs
        self.action_dim = int(env.action_dim)
        self.rope_length = float(env.scene_config.rope_length)
        self.segments = int(env.scene_config.rope_segments)
        #: rope xy + goal xy + their difference, all normalised
        self.obs_dim = 6 * self.segments

        self._rng = np.random.default_rng(seed)
        self._episode = 0
        self._step = 0
        self._goals: np.ndarray = np.zeros((self.num_envs, self.segments * 7), dtype=np.float32)
        self._states: np.ndarray = np.zeros_like(self._goals)
        self._chamfer = np.zeros(self.num_envs)
        self._start_chamfer = np.zeros(self.num_envs)
        self._reached = np.zeros(self.num_envs, dtype=bool)
        #: episodes abandoned because the solver went non-finite
        self.diverged = 0
        self._last_divergence: str | None = None

    # -- currency conversion ----------------------------------------------------

    def _normalise(self, cloud: np.ndarray) -> np.ndarray:
        """``(..., 2)`` metres -> roughly ``[-1, 1]`` across the workspace."""
        return (cloud - WORKSPACE_CENTRE) / WORKSPACE_HALF

    def to_env_action(self, action: np.ndarray) -> np.ndarray:
        """``[-1, 1]^4`` -> metres in the workspace box. Pure scaling.

        Squashing rather than letting the env clamp means the policy's whole
        output range maps onto the box, so a saturated action is still a
        meaningful push instead of piling probability on the boundary.
        :meth:`clear_starts` then makes it *legal*.
        """
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        low, high = self.env.action_low, self.env.action_high
        return (low + 0.5 * (action + 1.0) * (high - low)).astype(np.float32)

    def clear_starts(self, env_actions: np.ndarray) -> np.ndarray:
        """Project every push's start point clear of that env's current rope."""
        return np.stack(
            [
                self._clear_start(a, rope_state.positions(s)[:, :2])
                for a, s in zip(env_actions, self._states, strict=True)
            ]
        ).astype(np.float32)

    @staticmethod
    def _clear_start(action: np.ndarray, cloud: np.ndarray) -> np.ndarray:
        """Slide one push's start point out to ``START_CLEARANCE`` from the rope.

        Not a convenience: ``START_CLEARANCE`` is part of the env's action
        semantics ("the tool must not start inside it"), and
        ``sample_push_action`` guarantees it for every random action, so the
        contact solver has only ever been exercised on pushes that respect it. A
        policy has no such guarantee — it can command a descent straight down
        onto the rope, which hands the solver a deep penetration and drove it
        non-finite during training. Projecting confines the policy to the action
        set the env is actually tuned for, instead of leaving a corner of the box
        that detonates the sim.
        """
        box_low = np.array([WORKSPACE_X[0], WORKSPACE_Y[0]])
        box_high = np.array([WORKSPACE_X[1], WORKSPACE_Y[1]])
        start = action[:2].copy()
        if float(np.linalg.norm(start - cloud, axis=1).min()) >= START_CLEARANCE:
            return action

        # Escape *perpendicular* to the rope, not away from the nearest segment:
        # the rope is a curve, so stepping away from its closest point slides
        # along the axis and lands next to the neighbouring segment instead.
        axis = cloud[-1] - cloud[0]
        if float(np.linalg.norm(axis)) < 1e-9:
            axis = np.array([1.0, 0.0])
        normal = np.array([-axis[1], axis[0]])
        normal = normal / float(np.linalg.norm(normal))
        # Prefer the side the start is already on, so the push barely moves.
        preferred = np.sign(float(np.dot(start - cloud.mean(axis=0), normal))) or 1.0

        # Candidates are verified rather than trusted: the perpendicular is only
        # exact for a straight rope, and clipping into the box can undo an escape.
        best, best_gap = None, -np.inf
        for side in (preferred, -preferred):
            for scale in (1.0, 1.5, 2.0, 3.0):
                candidate = np.clip(
                    start + normal * side * START_CLEARANCE * scale, box_low, box_high
                )
                gap = float(np.linalg.norm(candidate - cloud, axis=1).min())
                if gap >= START_CLEARANCE:
                    return np.concatenate([candidate, action[2:]])
                if gap > best_gap:
                    best, best_gap = candidate, gap
        # Nothing cleared — the rope spans the reachable width here. Take the
        # roomiest point rather than a guaranteed penetration.
        return np.concatenate([best if best is not None else start, action[2:]])

    def _observe(self) -> np.ndarray:
        rope = np.stack([rope_state.positions(s)[:, :2] for s in self._states])
        goal = np.stack([rope_state.positions(g)[:, :2] for g in self._goals])
        rope_n, goal_n = self._normalise(rope), self._normalise(goal)
        obs = np.concatenate([rope_n, goal_n, rope_n - goal_n], axis=1)
        return obs.reshape(self.num_envs, -1).astype(np.float32)

    def _chamfer_to_goal(self, states: np.ndarray) -> np.ndarray:
        return np.array(
            [
                rope_state.chamfer_distance(rope_state.positions(s), rope_state.positions(g))
                for s, g in zip(states, self._goals, strict=True)
            ]
        )

    # -- MDP --------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Fresh starts and goals for every env; returns ``(num_envs, obs_dim)``."""
        seeds = [int(s) for s in self._rng.integers(0, 2**31 - 1, size=self.num_envs)]
        starts = self.env.sample_random_start_state(seeds)
        goal_seeds = [int(s) for s in self._rng.integers(0, 2**31 - 1, size=self.num_envs)]
        self._goals = self.env.sample_random_goal_state(goal_seeds, starts)
        _, self._states = self.env.reset(seeds, starts)
        self._chamfer = self._chamfer_to_goal(self._states)
        #: where this episode started, so progress can be reported as distance
        #: *closed* — the only figure comparable across runs, since absolute
        #: Chamfer depends on which goals a seed happened to draw
        self._start_chamfer = self._chamfer.copy()
        self._reached = np.zeros(self.num_envs, dtype=bool)
        self._step = 0
        self._episode += 1
        return self._observe()

    def step(
        self, actions: np.ndarray, on_frame: Any = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """One push per env. Returns ``(obs, reward, done, info)``.

        ``done`` is the horizon, shared by every env — the caller resets the whole
        batch. A reached goal does not end the episode; it is recorded and the
        bonus is paid once, which keeps the batch synchronous.
        """
        env_actions = self.clear_starts(self.to_env_action(actions))
        try:
            _, states = self.env.step(env_actions[:, None, :], on_frame=on_frame)
        except RuntimeError as exc:
            # The solver went non-finite. Clearing the start point (above) makes
            # this rare, but the sim is only marginally stable under some contact
            # states and fails stochastically, so a long run must survive it
            # rather than die at step 2240 of 200000. Recovery is a full reset:
            # it rewrites every body pose from finite states and clears the
            # solver history, so the NaN cannot persist. The episode is
            # abandoned, not scored — paying a penalty here would teach the
            # policy about the integrator rather than about the rope.
            self.diverged += 1
            self._last_divergence = str(exc)
            # Read the verdicts before resetting clears them, so the logged
            # success rate is a number rather than a NaN in the dashboard.
            reached = self._reached.copy()
            obs = self.reset()
            aborted: dict[str, Any] = {
                "chamfer": self._chamfer.copy(),
                "reached": reached,
                "success_rate": float(reached.mean()),
                "final": True,
                "diverged": True,
                "closed": np.zeros(self.num_envs),
            }
            zero = np.zeros(self.num_envs, dtype=np.float32)
            return obs, zero, np.ones(self.num_envs, dtype=bool), aborted
        self._states = states[:, -1]

        chamfer = self._chamfer_to_goal(self._states)
        # Potential-based: what this push closed, in rope-lengths.
        reward = self.cfg.reward_scale * (self._chamfer - chamfer) / self.rope_length
        newly = (chamfer < rope_state.SUCCESS_CHAMFER_M) & ~self._reached
        reward = reward + self.cfg.success_bonus * newly
        self._reached |= newly
        self._chamfer = chamfer

        self._step += 1
        done = np.full(self.num_envs, self._step >= self.cfg.horizon, dtype=bool)
        info: dict[str, Any] = {
            "chamfer": chamfer.copy(),
            "reached": self._reached.copy(),
            "success_rate": float(self._reached.mean()),
            "final": bool(done[0]),
            "diverged": False,
            # Positive = the episode moved the rope towards its goal. Directly
            # comparable to the random-action floor, which absolute Chamfer is
            # not: different seeds draw different goals.
            "closed": (self._start_chamfer - chamfer).copy(),
        }
        return self._observe(), reward.astype(np.float32), done, info

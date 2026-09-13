# Rope manipulation task, ported from DINO-WM's env/deformable_env
# (https://dino-wm.github.io/, MIT); simulated on NVIDIA Newton instead of PyFlex.
"""Rope-manipulation :class:`AgentEnv` on Newton, with a Franka pushing the rope.

A port of DINO-WM's PyFlex ``env/deformable_env`` rope task (MIT, Gaoyue Zhou et
al.) onto the Newton physics engine. What carries over: the 4-D planar push
primitive, one observation frame per primitive, a dummy proprio channel, a rope
point cloud as the privileged state, goals as rigid transforms of the start rope,
and Chamfer distance as the metric. What does not: PyFlex's particle rope becomes
a Cosserat rod, PyBullet's IK becomes Newton's GPU IK solver, the xArm6 becomes a
Franka FR3, and FleX world units become metres (docs/envs/rope.md).

The simulator is built lazily on first use, so :meth:`evaluate` — a pure function
of two states — never boots Newton, never needs CUDA, and can score stored states
in a dataloader worker.
"""

from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict
from jepa_agent.envs.rope import state as rope_state
from jepa_agent.envs.rope.config import (
    ROPE_PLACEMENT_MARGIN,
    WORKSPACE_X,
    WORKSPACE_Y,
    RopeSceneConfig,
)


class RopeAgentEnv(AgentEnv):
    """Franka pushing a rope on a table, one push primitive per ``step``."""

    action_dim = 4
    """``[x_start, y_start, x_end, y_end]``: where the tool tip enters the table
    plane and where it leaves it. One action is a whole approach-sweep-retract
    primitive, not a per-timestep joint command."""

    def __init__(
        self,
        image_size: int = 224,
        device: str | None = None,
        settle_frames_on_reset: int = 0,
        start_settle_frames: int = 60,
        **scene_overrides: Any,
    ) -> None:
        self.image_size = int(image_size)
        # Zero by default: a restored state was recorded at rest, and the scene's
        # reset is bit-exact, so re-settling would only perturb it. Raise it when
        # restoring a hand-built state (e.g. a goal from ``transform_state``) that
        # has not been through the simulator.
        self.settle_frames_on_reset = int(settle_frames_on_reset)
        # Distinct from the above, and not optional: a *sampled* start must be an
        # equilibrium. The rope is placed by rigidly transforming the model's
        # build pose, which is not one — simulating it settles the rope ~1.4 cm
        # (0.8 cm of Chamfer) on the first frames. Without this every episode
        # would begin with a visible unphysical lurch that no action caused.
        # 60 frames converges the lurch; it does not stop the rope entirely, which
        # creeps slowly forever (docs/envs/rope.md, "Settling and creep").
        self.start_settle_frames = int(start_settle_frames)
        # Validated eagerly: an unknown knob should fail at construction, not
        # twenty minutes into a sweep when the sim is first touched.
        self.scene_config = RopeSceneConfig(image_size=self.image_size, **scene_overrides)
        self._device = device
        self._scene: Any = None

        self.action_low = np.array(
            [WORKSPACE_X[0], WORKSPACE_Y[0], WORKSPACE_X[0], WORKSPACE_Y[0]], dtype=np.float32
        )
        self.action_high = np.array(
            [WORKSPACE_X[1], WORKSPACE_Y[1], WORKSPACE_X[1], WORKSPACE_Y[1]], dtype=np.float32
        )

    # -- sim construction (lazy) ------------------------------------------------

    @property
    def scene(self) -> Any:
        if self._scene is None:
            from jepa_agent.envs.rope.scene import RopeScene

            self._scene = RopeScene(self.scene_config, device=self._device)
        return self._scene

    def close(self) -> None:
        self._scene = None

    # -- observations -----------------------------------------------------------

    def _obs(self) -> ObsDict:
        # Proprio mirrors the dataset convention shared with PushT/ManiSkill: a
        # zero placeholder. DINO-WM's rope env does the same — the tool returns
        # to the same home pose between primitives, so there is nothing about the
        # arm that the next action depends on.
        return {
            "visual": self.scene.render("obs"),
            "proprio": np.zeros(1, dtype=np.float32),
        }

    # -- AgentEnv surface -------------------------------------------------------

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """A straight rope at a random in-plane pose, at rest on the table.

        DINO-WM builds its rope straight and varies only ``z_rotation``; the
        episode's shape variety comes from the random pushes, not the start. This
        draws a yaw in ``[0, pi)`` (a rope is symmetric end-for-end, so the other
        half-turn adds nothing) and a centre far enough inside the workspace that
        the whole rope fits.
        """
        rng = np.random.default_rng(int(seed))
        self.scene.reset(None)
        base = self.scene.rope_state()

        yaw = float(rng.uniform(0.0, np.pi))
        length = self.scene_config.rope_length
        half = 0.5 * length * np.array([abs(np.cos(yaw)), abs(np.sin(yaw))])
        low, high = self._placement_bounds(half)
        centre = rng.uniform(low, high)
        current = rope_state.positions(base)[:, :2].mean(axis=0)
        placed = rope_state.transform_state(base, yaw, tuple(centre - current))

        self.scene.reset(placed)
        self.scene.settle(self.start_settle_frames)
        return self.scene.rope_state()

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """A goal rope: the start rope yawed and shifted, as DINO-WM does.

        Upstream's rope goal is ``transfer_state(state, scale=1, theta~U(0, 90 deg),
        delta~U(-1, 1))`` — the start rope rigidly moved, never re-simulated, so the
        goal is always a physically achievable rope shape. Here the offset is drawn
        in metres and clamped so the goal stays on the table.
        """
        rng = np.random.default_rng(int(seed))
        yaw = float(rng.uniform(0.0, 0.5 * np.pi))
        reach = 0.5 * self.scene_config.rope_length
        delta = rng.uniform(-reach, reach, size=2)

        goal = rope_state.transform_state(start_state, yaw, (float(delta[0]), float(delta[1])))
        # Slide the whole goal back inside the placement box rather than rejecting
        # the draw, so goal sampling always terminates. Clamping the extremes
        # rather than the centroid keeps the whole rope inside, whatever its yaw.
        cloud = rope_state.positions(goal)[:, :2]
        extent = 0.5 * (cloud.max(axis=0) - cloud.min(axis=0))
        low, high = self._placement_bounds(extent)
        centre = 0.5 * (cloud.max(axis=0) + cloud.min(axis=0))
        shift = np.clip(centre, low, high) - centre
        if np.any(shift):
            goal = rope_state.transform_state(goal, 0.0, (float(shift[0]), float(shift[1])))
        return goal

    def _placement_bounds(self, half_extent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centre bounds keeping a rope of the given half-extent inside the action
        box with ``ROPE_PLACEMENT_MARGIN`` of approach room on every side.

        Collapses to the box's midpoint on an axis too short to hold the rope,
        rather than emitting an inverted range — ``rng.uniform(lo, hi)`` with
        ``lo > hi`` returns values outside both bounds instead of failing.
        """
        box_low = np.array([WORKSPACE_X[0], WORKSPACE_Y[0]]) + ROPE_PLACEMENT_MARGIN
        box_high = np.array([WORKSPACE_X[1], WORKSPACE_Y[1]]) - ROPE_PLACEMENT_MARGIN
        low, high = box_low + half_extent, box_high - half_extent
        mid = 0.5 * (box_low + box_high)
        too_short = low > high
        return np.where(too_short, mid, low), np.where(too_short, mid, high)

    def sample_random_action(self, seed: int, state: np.ndarray) -> np.ndarray:
        """One random push aimed through the rope described by ``state``.

        Not part of the :class:`AgentEnv` contract — data collection and the
        rollout video need it, and it must be resampled each step because a
        useful push depends on where the rope currently is.
        """
        return rope_state.sample_push_action(np.random.default_rng(int(seed)), state)

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.scene.reset(np.asarray(state, dtype=np.float32))
        self.scene.settle(self.settle_frames_on_reset)
        return self._obs(), self.scene.rope_state()

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(f"rope expects actions (T, {self.action_dim}), got {actions.shape}")
        frames, proprios, states = [], [], []
        for action in actions:
            # Out-of-reach endpoints would leave IK saturated against the joint
            # limits and the tool somewhere other than commanded; clamp instead.
            self.scene.push(np.clip(action, self.action_low, self.action_high))
            rope = self.scene.rope_state()
            if not np.isfinite(rope).all():
                # Loud, not silent: a diverged solver otherwise returns NaN states
                # that flow into a dataset or a planner and are hard to trace back.
                raise RuntimeError(
                    f"rope sim diverged during a push (model={self.scene_config.rope_model}, "
                    f"action={np.asarray(action).tolist()}); the state is not finite"
                )
            frames.append(self.scene.render("obs"))
            proprios.append(np.zeros(1, dtype=np.float32))
            states.append(rope)
        obs: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        return obs, np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        distance = rope_state.chamfer_distance(
            rope_state.positions(state), rope_state.positions(np.asarray(task))
        )
        return EvalResult(
            success=distance < rope_state.SUCCESS_CHAMFER_M,
            metrics={"chamfer_distance": distance},
        )

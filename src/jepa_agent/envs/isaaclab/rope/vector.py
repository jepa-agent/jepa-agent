# Rope manipulation task, adapted from DINO-WM's env/deformable_env (MIT).
"""Batched rope env: N independent worlds inside ONE Newton model.

This is not process- or thread-level vectorization. Every environment is a world
in a single model, stepped by the same kernel launches, because the rope env is
kernel-**dispatch** bound rather than work bound: frame cost is flat from 4 to 96
rope bodies, so the kernels are running on a handful of elements when they could
run on N times as many for the same launches (docs/envs/rope.md, "Cost").

Worlds are replicated without spatial offset, so they share coordinates. Newton
keeps them in separate collision groups, and the raytracer renders each world
separately, so overlapping costs nothing and keeps one camera pose for all.

The single-world :class:`~jepa_agent.envs.isaaclab.rope.wrapper.RopeAgentEnv` remains the
reference implementation of the task's semantics; this mirrors it with a leading
env axis.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, ObsDict
from jepa_agent.envs.corruption import CORRUPTIONS, corrupt_obs_dict
from jepa_agent.envs.isaaclab import require_isaaclab
from jepa_agent.envs.isaaclab.rope import state as rope_state
from jepa_agent.envs.isaaclab.rope.config import RopeSceneConfig
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv
from jepa_agent.envs.vector import VectorAgentEnv, evaluate_states


class RopeVectorAgentEnv(VectorAgentEnv):
    """``num_envs`` ropes pushed in lockstep, one Newton model behind them all."""

    action_dim = RopeAgentEnv.action_dim

    def __init__(
        self,
        num_envs: int,
        image_size: int = 224,
        device: str | None = None,
        settle_frames_on_reset: int = 0,
        start_settle_frames: int = 60,
        render_obs: bool = True,
        corruption: str | None = None,
        **scene_overrides: Any,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if "world_count" in scene_overrides:
            raise TypeError("world_count is set by num_envs, not as a scene override")
        self._num_envs = int(num_envs)
        self.image_size = int(image_size)
        self.settle_frames_on_reset = int(settle_frames_on_reset)
        self.start_settle_frames = int(start_settle_frames)
        #: Rendering is cheap but not free at scale (it is real pixel work, unlike
        #: the solver), and a state-based agent never looks at it. Off means the
        #: visual channel comes back as a zero-size array rather than a lie.
        self.render_obs = bool(render_obs)
        if corruption is not None and corruption not in CORRUPTIONS:
            raise ValueError(f"Unknown corruption {corruption!r}; choose from {list(CORRUPTIONS)}")
        self.corruption = corruption
        self.scene_config = RopeSceneConfig(
            image_size=self.image_size, world_count=self._num_envs, **scene_overrides
        )
        self._device = device
        self._scene: Any = None
        #: pure-only twin: everything on it that this class delegates to
        #: (``evaluate``, goal sampling, action bounds) is simulator-free, so
        #: touching it never builds a second Newton model
        self._pure = RopeAgentEnv(image_size=self.image_size, **scene_overrides)
        self.action_low = self._pure.action_low
        self.action_high = self._pure.action_high

    # -- sim construction (lazy, exactly as the single-env wrapper) --------------

    @property
    def scene(self) -> Any:
        if self._scene is None:
            require_isaaclab()
            from jepa_agent.envs.isaaclab.rope.scene import RopeScene

            self._scene = RopeScene(self.scene_config, device=self._device)
        return self._scene

    @property
    def num_envs(self) -> int:
        return self._num_envs

    def close(self) -> None:
        if self._scene is not None:
            self._scene.close()
            self._scene = None

    # -- observations -----------------------------------------------------------

    def _obs(self) -> ObsDict:
        visual = (
            self.scene.render("obs")
            if self.render_obs
            else np.zeros((self._num_envs, 0, 0, 3), dtype=np.uint8)
        )
        obs = {"visual": visual, "proprio": np.zeros((self._num_envs, 1), dtype=np.float32)}
        return corrupt_obs_dict(obs, self.corruption, seed=None) if self.render_obs else obs

    def _check_params(self, params: Sequence[Mapping[str, Any]] | None) -> None:
        """The rope env has no per-episode knobs; a non-empty mapping is a caller
        bug, and silently ignoring it would hide a whole sweep axis."""
        if params and any(p for p in params):
            raise TypeError(f"{type(self).__name__} takes no per-episode params, got {params}")

    # -- VectorAgentEnv surface -------------------------------------------------

    def sample_random_start_state(
        self, seeds: Sequence[int], params: Sequence[Mapping[str, Any]] | None = None
    ) -> np.ndarray:
        """One settled start rope per env, from one shared settle of the batch."""
        self._check_params(params)
        if len(seeds) != self._num_envs:
            raise ValueError(f"expected {self._num_envs} seeds, got {len(seeds)}")
        self.scene.reset(None)
        base = self.scene.rope_state()[0]
        length = self.scene_config.rope_length
        placed = np.stack(
            [
                rope_state.random_start_placement(s, base, length, config=self.scene_config)
                for s in seeds
            ]
        )
        self.scene.reset(placed)
        # One settle for the whole batch — the reason this is worth batching at
        # all: the single-env path pays these 60 frames per environment.
        self.scene.settle(self.start_settle_frames)
        return self.scene.rope_state()

    def sample_random_goal_state(
        self,
        seeds: Sequence[int],
        start_states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        """Pure, per member — goals are rigid transforms of the start rope."""
        self._check_params(params)
        starts = np.asarray(start_states)
        if len(seeds) != len(starts):
            raise ValueError(f"{len(seeds)} seeds for {len(starts)} start states")
        return np.stack(
            [
                self._pure.sample_random_goal_state(s, start)
                for s, start in zip(seeds, starts, strict=True)
            ]
        )

    def sample_random_action(self, seeds: Sequence[int], states: np.ndarray) -> np.ndarray:
        """One random push per env, aimed through that env's own rope. Pure."""
        return np.stack(
            [
                self._pure.sample_random_action(s, state)
                for s, state in zip(seeds, states, strict=True)
            ]
        )

    def reset(
        self,
        seeds: Sequence[int],
        states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        self._check_params(params)
        states = np.asarray(states, dtype=np.float32)
        if len(states) != self._num_envs:
            raise ValueError(f"expected {self._num_envs} states, got {len(states)}")
        self.scene.reset(states)
        self.scene.settle(self.settle_frames_on_reset)
        return self._obs(), self.scene.rope_state()

    def step(self, actions: np.ndarray, on_frame: Any = None) -> tuple[ObsDict, np.ndarray]:
        """``(B, T, 4)`` actions -> ``(B, T, ...)`` frames and ``(B, T, S)`` states.

        The batch advances together: one ``T`` step is one push in every world.
        ``on_frame`` is called once per *simulated* frame, not per push — the
        hook a video recorder needs to see the arm move rather than only the
        before-and-after of each push.
        """
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 3 or actions.shape[0] != self._num_envs or actions.shape[2] != 4:
            raise ValueError(f"rope expects actions ({self._num_envs}, T, 4), got {actions.shape}")
        frames, states = [], []
        for step in range(actions.shape[1]):
            # Out-of-reach endpoints would leave IK saturated against the joint
            # limits and the tool somewhere other than commanded; clamp instead.
            self.scene.push(
                np.clip(actions[:, step], self.action_low, self.action_high), on_frame=on_frame
            )
            rope = self.scene.rope_state()
            if not np.isfinite(rope).all():
                bad = np.flatnonzero(~np.isfinite(rope).all(axis=1))
                raise RuntimeError(
                    f"rope sim diverged during a push ("
                    f"worlds={bad.tolist()}); the state is not finite"
                )
            states.append(rope)
            frames.append(self._obs())
        obs: ObsDict = {key: np.stack([f[key] for f in frames], axis=1) for key in frames[0]}
        return obs, np.stack(states, axis=1)

    def evaluate(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        """Pure and simulator-free, exactly as the single-env criterion."""
        states = np.asarray(states)
        if len(states) != len(tasks):
            raise ValueError(f"{len(states)} states for {len(tasks)} tasks")
        per_env = [
            evaluate_states(self._pure.evaluate, state, task)
            for state, task in zip(states, tasks, strict=True)
        ]
        return {key: np.stack([e[key] for e in per_env]) for key in per_env[0]}

    def sub_env(self, index: int) -> AgentEnv:
        """Not available: the members are worlds inside one model, not envs.

        Handing out a real member would mean a second Newton model with its own
        GPU state, which is the opposite of why this class exists. Build a
        single-world :class:`RopeAgentEnv` for per-sample protocols.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no separable member envs — its environments are "
            "worlds inside one Newton model. Construct a RopeAgentEnv for per-sample use."
        )

"""TwoRoomAgentEnv: the numpy-boundary AgentEnv surface over DotWallEnv.

Visual observations are float32 HWC in [0, 255] — the resize happens on float
pixels exactly as in the environment the datasets were collected with, so no
uint8 quantization is introduced at the boundary.

This env has no gymnasium surface, so it vectorizes with
``SyncVectorAgentEnv`` only (its rollouts are cheap in-process tensor math;
subprocess workers would buy nothing).
"""

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import torch
from torchvision import transforms

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.shifts import ShiftSpec
from jepa_agent.envs.tworoom.env import DotWallEnv, TwoRoomConfig

SUCCESS_DIST = 4.5  # pixels, on the raw 65px grid


class TwoRoomAgentEnv(BaseEnvWrapper):
    SUPPORTED_SHIFT_AXES: ClassVar[frozenset[str]] = frozenset({"layout"})

    def __init__(
        self,
        shift: ShiftSpec | None = None,
        render_size: int = 224,
        img_size: int = 65,
        wall_location: int = 32,
        door_location: int = 30,
        device: str = "cpu",
    ) -> None:
        super().__init__(shift=shift)
        if self.shift.layout is not None:
            if self.shift.layout.wall_location is not None:
                wall_location = self.shift.layout.wall_location
            if self.shift.layout.door_location is not None:
                door_location = self.shift.layout.door_location

        config = TwoRoomConfig(
            img_size=img_size,
            fix_wall=True,
            fix_wall_location=wall_location,
            fix_door_location=door_location,
        )
        self.env = DotWallEnv(config, device=device)
        self.action_dim = 2
        self.transform = transforms.Resize((render_size, render_size), antialias=True)

    def _to_boundary_obs(self, obs: dict[str, torch.Tensor]) -> ObsDict:
        """Torch CHW float [0,255] -> resized numpy HWC float32."""
        visual = self.transform(obs["visual"]).permute(1, 2, 0)
        return {
            "visual": visual.cpu().numpy().astype(np.float32),
            "proprio": obs["proprio"].cpu().numpy().astype(np.float32),
        }

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """(start, goal) on opposite sides of the wall — the cross-wall task."""
        return self.env.generate_random_state(seed)

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.seed(seed)
        self.env.set_init_state(init_state)
        obs, state = self.env.reset()
        return self._to_boundary_obs(obs), state.cpu().numpy().astype(np.float64)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        obses, rewards, dones, states = [], [], [], []
        for action in np.asarray(actions):
            obs, reward, done, info = self.env.step(torch.as_tensor(action, dtype=torch.float32))
            obses.append(self._to_boundary_obs(obs))
            rewards.append(reward)
            dones.append(done)
            states.append(info["state"].cpu().numpy().astype(np.float64))
        return (
            stack_obs_dicts(obses),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(dones, dtype=bool),
            {"state": np.stack(states)},
        )

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < SUCCESS_DIST)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        """Per-sample layout from goal sources: move the wall and door."""
        if "fix_wall_location" not in env_info and "fix_door_location" not in env_info:
            return

        def as_int(value: Any) -> int:
            return int(value.item() if hasattr(value, "item") else value)

        self.env.set_layout(
            wall_location=as_int(env_info["fix_wall_location"]),
            door_location=as_int(env_info["fix_door_location"]),
        )

"""TwoRoomAgentEnv: the numpy-boundary AgentEnv surface over DotWallEnv.

Visual observations are float32 HWC in [0, 255] — the resize happens on float
pixels exactly as in the environment the datasets were collected with, so no
uint8 quantization is introduced at the boundary.

This env has no gymnasium surface, so it vectorizes with
``SyncVectorAgentEnv`` only (its rollouts are cheap in-process tensor math;
subprocess workers would buy nothing).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.tworoom.env import DotWallEnv, TwoRoomConfig

SUCCESS_DIST = 4.5  # pixels, on the raw 65px grid


class TwoRoomAgentEnv(AgentEnv):
    """``wall_location`` / ``door_location`` are the layout knobs (pixels on the
    raw grid); the same two can be set per sample through :meth:`update_env`."""

    def __init__(
        self,
        render_size: int = 224,
        img_size: int = 65,
        wall_location: int = 32,
        door_location: int = 30,
        device: str = "cpu",
    ) -> None:
        self._goal_state: np.ndarray | None = None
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

    def bind_goal(self, goal_state: np.ndarray) -> None:
        self._goal_state = np.asarray(goal_state, dtype=np.float64)

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.seed(seed)
        self.env.set_init_state(state)
        obs, state_0 = self.env.reset()
        return self._to_boundary_obs(obs), state_0.cpu().numpy().astype(np.float64)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        obses, states = [], []
        for action in np.asarray(actions):
            obs, _reward, _done, info = self.env.step(torch.as_tensor(action, dtype=torch.float32))
            obses.append(self._to_boundary_obs(obs))
            states.append(info["state"].cpu().numpy().astype(np.float64))
        return stack_obs_dicts(obses), np.stack(states)

    def evaluate(self, state: np.ndarray) -> EvalResult:
        if self._goal_state is None:
            raise RuntimeError(f"{type(self).__name__}: bind_goal() before evaluate()")
        goal_state, cur_state = self._goal_state, np.asarray(state, dtype=np.float64)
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

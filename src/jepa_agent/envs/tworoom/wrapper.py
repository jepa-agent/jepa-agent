"""TwoRoomAgentEnv: the numpy-boundary AgentEnv surface over DotWallEnv.

Visual observations are float32 HWC in [0, 255] — the resize happens on float
pixels exactly as in the environment the datasets were collected with, so no
uint8 quantization is introduced at the boundary.

This env has no gymnasium surface, so it vectorizes with
``SyncVectorAgentEnv`` only (its rollouts are cheap in-process tensor math;
subprocess workers would buy nothing).
"""

from typing import Any

import numpy as np
import torch
from torchvision import transforms

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.tworoom.env import DotWallEnv, TwoRoomConfig

SUCCESS_DIST = 4.5  # pixels, on the raw 65px grid


def _as_int(value: Any) -> int:
    return int(value.item() if hasattr(value, "item") else value)


class TwoRoomAgentEnv(AgentEnv):
    """``wall_location`` / ``door_location`` are the layout knobs (pixels on the
    raw grid); :meth:`reset` may override either for one episode."""

    def __init__(
        self,
        render_size: int = 224,
        img_size: int = 65,
        wall_location: int = 32,
        door_location: int = 30,
        device: str = "cpu",
    ) -> None:
        self._layout = (int(wall_location), int(door_location))  # the env's setting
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

    def _wall(self, wall_location: Any | None) -> int:
        """The episode's wall: the given knob, else the constructor's."""
        return self._layout[0] if wall_location is None else _as_int(wall_location)

    def sample_random_start_state(
        self, seed: int, *, wall_location: Any | None = None, door_location: Any | None = None
    ) -> np.ndarray:
        """A random position in either room of the episode's layout (the env's
        own sampler; the door does not enter)."""
        del door_location  # the same knobs as reset; positions depend on the wall only
        return self.env.generate_random_state(seed, self._wall(wall_location))[0]

    def sample_random_goal_state(
        self,
        seed: int,
        start_state: np.ndarray,
        *,
        wall_location: Any | None = None,
        door_location: Any | None = None,
    ) -> np.ndarray:
        """A random position in the room the start is NOT in — the cross-wall
        task under the episode's layout. The env's sampler yields one point per
        room; the one across the wall from ``start_state`` is the goal (for the
        sampler's own start, that is the legacy pair's goal)."""
        del door_location
        wall = self._wall(wall_location)
        left, right = sorted(self.env.generate_random_state(seed, wall), key=lambda p: p[0])
        return right if start_state[0] < wall else left

    def reset(
        self,
        seed: int,
        state: np.ndarray,
        *,
        wall_location: Any | None = None,
        door_location: Any | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        """Per-episode layout (the dataset's per-trajectory wall and door; ints
        or 0-d tensors) for this episode only; a knob left out reverts to the
        constructor value."""
        wall = self._layout[0] if wall_location is None else _as_int(wall_location)
        door = self._layout[1] if door_location is None else _as_int(door_location)
        if (wall, door) != (int(self.env.wall_x.item()), int(self.env.hole_y.item())):
            self.env.set_layout(wall_location=wall, door_location=door)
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

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal_state = np.asarray(task, dtype=np.float64)
        cur_state = np.asarray(state, dtype=np.float64)
        success = bool(np.linalg.norm(goal_state[:2] - cur_state[:2]) < SUCCESS_DIST)
        state_dist = float(np.linalg.norm(goal_state - cur_state))
        return EvalResult(success=success, metrics={"state_dist": state_dist})

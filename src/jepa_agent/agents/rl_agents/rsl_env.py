"""The rope task as an ``rsl_rl.env.VecEnv``.

rsl_rl expects what this env already is: N environments stepped in lockstep on
one device, with the env owning its own resets. That is exactly the shape of
``RopeVectorAgentEnv`` (N worlds in one Newton model), so the adapter is a
currency change — numpy to torch, dict to ``TensorDict`` — rather than a
vectorization layer.

Two contract details that matter and are easy to get silently wrong:

* **Every termination here is a time-out.** The rope task has no absorbing
  state; episodes end because the horizon does. rsl_rl distinguishes the two via
  ``extras["time_outs"]``, and uses it to bootstrap the value at truncation. Omit
  it and the agent is trained to believe the world ends every ``horizon`` pushes.
* **The env resets itself.** rsl_rl reads the observation returned by ``step``
  as the start of the next episode, so the reset has to happen inside ``step``
  and the post-reset observation is what comes back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask


class RopeRslVecEnv(VecEnv):
    """``RopeGoalTask`` behind rsl_rl's vectorized-env contract.

    One observation group, ``"policy"``: this baseline is already privileged
    (it reads the rope state), so there is nothing extra to give a critic that
    the actor does not also see. An asymmetric setup would add a "privileged"
    group here and point ``obs_groups["critic"]`` at it.
    """

    def __init__(self, task: RopeGoalTask, device: str | torch.device = "cuda") -> None:
        self.task = task
        self.device = torch.device(device)
        self.num_envs = task.num_envs
        self.num_actions = task.action_dim
        self.max_episode_length = task.cfg.horizon
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # rsl_rl's logger records this next to the run; it is the env half of
        # "what produced this checkpoint".
        self.cfg: dict[str, Any] = {
            "num_envs": self.num_envs,
            "horizon": task.cfg.horizon,
            "success_bonus": task.cfg.success_bonus,
            "reward_scale": task.cfg.reward_scale,
            "rope_model": task.env.scene_config.rope_model,
            "rope_segments": task.env.scene_config.rope_segments,
            "obs_dim": task.obs_dim,
        }
        self._obs = self.to_obs(task.reset())

    # -- helpers ----------------------------------------------------------------

    def to_obs(self, obs: np.ndarray) -> TensorDict:
        """``(num_envs, obs_dim)`` numpy -> the grouped TensorDict rsl_rl models
        consume. Public because evaluation and video need the same currency."""
        return TensorDict(
            {"policy": torch.as_tensor(obs, dtype=torch.float32, device=self.device)},
            batch_size=[self.num_envs],
            device=self.device,
        )

    # -- VecEnv surface ---------------------------------------------------------

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        action = actions.detach().cpu().numpy()
        obs, reward, done, info = self.task.step(action)
        self.episode_length_buf += 1

        extras: dict[str, Any] = {}
        if done.any():
            # Reset inside step, and hand back the post-reset observation: the
            # runner treats whatever step returns as the next episode's start.
            obs = self.task.reset()
            self.episode_length_buf.zero_()
        # Every termination is the horizon expiring, never a terminal state, so
        # the whole done vector is a time-out and the value must be bootstrapped.
        extras["time_outs"] = torch.as_tensor(
            done.astype(np.float32), dtype=torch.float32, device=self.device
        )
        log = {
            "/rope/chamfer": float(np.median(info["chamfer"])),
            "/rope/closed": float(np.median(info["closed"])),
            "/rope/success_rate": float(info["success_rate"]),
            "/rope/diverged": float(self.task.diverged),
        }
        extras["log"] = log

        self._obs = self.to_obs(obs)
        return (
            self._obs,
            torch.as_tensor(reward, dtype=torch.float32, device=self.device),
            torch.as_tensor(done.astype(np.float32), dtype=torch.float32, device=self.device),
            extras,
        )

    def reset(self) -> tuple[TensorDict, dict[str, Any]]:
        """Not on the ABC, but callers and older rsl_rl entry points expect it."""
        self._obs = self.to_obs(self.task.reset())
        self.episode_length_buf.zero_()
        return self._obs, {}

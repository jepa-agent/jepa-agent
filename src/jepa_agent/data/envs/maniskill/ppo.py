"""ManiSkill3's state-based PPO baseline, as the policy of the ManiSkill collectors.

ManiSkill3 publishes the final checkpoint of its PPO baseline per task and controller in
:data:`OFFICIAL_REPO`: the state dict of a CleanRL-style actor-critic over the task state
vector that :meth:`jepa_agent.envs.maniskill.state.ManiSkillTask.build_state` reads from
the live sim, so the policy can act from any restored or replayed state. Only the actor is
used. :meth:`PPOPolicy.official` downloads the checkpoint for a registry task (cached by
``huggingface_hub``) and loads it at the task's widths.
"""

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from jepa_agent.envs.maniskill.state import TASKS, ManiSkillTask

#: ManiSkill3's demonstrations dataset, which holds the PPO baseline's final checkpoint per
#: task and controller, pinned to the commit the collections were made with.
OFFICIAL_REPO = "haosulab/ManiSkill_Demonstrations"
OFFICIAL_REVISION = "d674485bbffdd533914e52d272fdda34c0515608"


def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.Tanh(),
        nn.Linear(256, 256),
        nn.Tanh(),
        nn.Linear(256, 256),
        nn.Tanh(),
        nn.Linear(256, out_dim),
    )


class _Agent(nn.Module):
    """Mirror of the PPO baseline's ``Agent``, so its state dicts load strictly."""

    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.critic = _mlp(obs_dim, 1)
        self.actor_mean = _mlp(obs_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))


def official_path(spec: ManiSkillTask) -> str:
    """Where :data:`OFFICIAL_REPO` keeps the baseline checkpoint for a task's env and controller."""
    return f"demos/{spec.env_id}/rl/ppo_{spec.control_mode}_ckpt.pt"


class PPOPolicy:
    """A PPO actor for registry task ``task``, acting on one state vector at a time in
    ``[-1, 1]``. ``state_dict`` is the baseline ``Agent``'s; a state dict for other widths
    than the task's fails to load."""

    def __init__(self, task: str, state_dict: Mapping[str, torch.Tensor]) -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task {task!r}; known: {sorted(TASKS)}")
        self.task = task
        spec = TASKS[task]
        self.obs_dim, self.action_dim = spec.state_dim, spec.action_dim
        self.agent = _Agent(self.obs_dim, self.action_dim)
        self.agent.load_state_dict(state_dict)
        self.agent.eval()
        self.std = torch.exp(self.agent.actor_logstd.detach()).reshape(-1)

    @classmethod
    def official(cls, task: str) -> "PPOPolicy":
        """ManiSkill3's PPO baseline for ``task``, from :data:`OFFICIAL_REPO` at
        :data:`OFFICIAL_REVISION`."""
        from huggingface_hub import hf_hub_download

        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task {task!r}; known: {sorted(TASKS)}")
        path = hf_hub_download(
            OFFICIAL_REPO,
            official_path(TASKS[task]),
            repo_type="dataset",
            revision=OFFICIAL_REVISION,
        )
        return cls(task, torch.load(path, map_location="cpu", weights_only=True))

    @torch.no_grad()
    def act(
        self, state: np.ndarray, *, deterministic: bool, generator: torch.Generator | None
    ) -> np.ndarray:
        if state.shape != (self.obs_dim,):
            raise ValueError(f"{self.task} policy expects a {self.obs_dim}-dim state")
        mean = self.agent.actor_mean(torch.as_tensor(state, dtype=torch.float32)[None])
        if not deterministic:
            if generator is None:
                raise ValueError("Stochastic actions need an explicit generator")
            mean = mean + self.std * torch.randn(mean.shape, generator=generator)
        return mean.clamp(-1.0, 1.0)[0].numpy().astype(np.float32)

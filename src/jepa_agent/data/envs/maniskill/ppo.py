"""Load state-based PPO actors for the ManiSkill collectors.

A policy checkpoint is the state dict of a CleanRL-style actor-critic (the ``Agent`` of
ManiSkill3's PPO baseline) over the task state vector that
:meth:`jepa_agent.envs.maniskill.state.ManiSkillTask.build_state` reads from the live sim,
so a policy can act from any restored or replayed state, plus the task, controller and
widths it was trained for. Only the actor is used. A run's checkpoints are
``<run>/ckpt_<stage>.pt``, named by stage tokens (``ppo65``, ``ppofinal:det``).

ManiSkill3 publishes its baseline's final checkpoints on the Hub (:data:`OFFICIAL_REPO`).
:func:`fetch_official` downloads one for a registry task and writes it as that task's
``ckpt_final.pt``::

    python -m jepa_agent.data.envs.maniskill.ppo --task maniskill_pushcube \\
        --out <ppo_root>/pushcube
"""

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from jepa_agent.envs.maniskill.state import TASKS, ManiSkillTask

STAGE_TOKEN = re.compile(r"^ppo(?P<stage>\d+|final)(?::(?P<mode>det))?$")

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


class _Actor(nn.Module):
    """Mirror of the PPO baseline's ``Agent`` so saved state dicts load unchanged."""

    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.critic = _mlp(obs_dim, 1)
        self.actor_mean = _mlp(obs_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))


class PPOPolicy:
    """A saved actor acting on one state vector at a time, in ``[-1, 1]``."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        self.task: str = checkpoint["task"]
        self.obs_dim = int(checkpoint["obs_dim"])
        self.action_dim = int(checkpoint["action_dim"])
        self.control_mode: str = checkpoint["control_mode"]
        self.iteration = checkpoint.get("iteration")
        if int(checkpoint["action_repeat"]) != 2:
            raise ValueError("PPO policies must share the collections' action_repeat=2")
        self.actor = _Actor(self.obs_dim, self.action_dim)
        self.actor.load_state_dict(checkpoint["state_dict"])
        self.actor.eval()
        self.std = torch.exp(self.actor.actor_logstd.detach()).reshape(-1)

    @classmethod
    def load(cls, path: Path) -> "PPOPolicy":
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    @torch.no_grad()
    def act(
        self, state: np.ndarray, *, deterministic: bool, generator: torch.Generator | None
    ) -> np.ndarray:
        if state.shape != (self.obs_dim,):
            raise ValueError(f"{self.task} policy expects a {self.obs_dim}-dim state")
        mean = self.actor.actor_mean(torch.as_tensor(state, dtype=torch.float32)[None])
        if not deterministic:
            if generator is None:
                raise ValueError("Stochastic actions need an explicit generator")
            mean = mean + self.std * torch.randn(mean.shape, generator=generator)
        return mean.clamp(-1.0, 1.0)[0].numpy().astype(np.float32)


def parse_stage(token: str) -> tuple[str, bool]:
    """``ppo65`` -> (``65``, stochastic); ``ppofinal:det`` -> (``final``, deterministic)."""
    match = STAGE_TOKEN.match(token)
    if match is None:
        raise ValueError(f"Not a PPO stage token: {token!r}")
    return match["stage"], match["mode"] == "det"


def stage_checkpoint(ppo_dir: Path, token: str) -> Path:
    stage, _ = parse_stage(token)
    path = ppo_dir / f"ckpt_{stage}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def official_path(spec: ManiSkillTask) -> str:
    """Where :data:`OFFICIAL_REPO` keeps the baseline checkpoint for a task's env and controller."""
    return f"demos/{spec.env_id}/rl/ppo_{spec.control_mode}_ckpt.pt"


def official_checkpoint(task: str, state_dict: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """The PPO baseline's ``state_dict`` for registry task ``task`` as a policy checkpoint.

    The baseline acts on ManiSkill's flat ``state`` observation, the task's state vector,
    under the task's controller, one action per control step; the collectors run every
    policy at ``action_repeat=2``, which the checkpoint records. The actor is loaded once
    here, so a checkpoint for another width fails before it is written."""
    spec = TASKS[task]
    checkpoint = {
        "task": task,
        "env_id": spec.env_id,
        "control_mode": spec.control_mode,
        "obs_dim": spec.state_dim,
        "action_dim": spec.action_dim,
        "action_repeat": 2,
        "iteration": "official",
        "source": f"{OFFICIAL_REPO}@{OFFICIAL_REVISION}/{official_path(spec)}",
        "state_dict": dict(state_dict),
    }
    PPOPolicy(checkpoint)
    return checkpoint


def fetch_official(task: str, out: Path) -> Path:
    """Download the PPO baseline's checkpoint for ``task`` and write it as
    ``out/ckpt_final.pt`` (the ``ppofinal`` stage)."""
    from huggingface_hub import hf_hub_download

    if task not in TASKS:
        raise ValueError(f"Unknown ManiSkill task {task!r}; known: {sorted(TASKS)}")
    local = hf_hub_download(
        OFFICIAL_REPO,
        official_path(TASKS[task]),
        repo_type="dataset",
        revision=OFFICIAL_REVISION,
    )
    checkpoint = official_checkpoint(task, torch.load(local, map_location="cpu", weights_only=True))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ckpt_final.pt"
    torch.save(checkpoint, path)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Registry name, e.g. maniskill_pushcube")
    parser.add_argument("--out", type=Path, required=True, help="The run folder to write into")
    args = parser.parse_args(argv)
    print(fetch_official(args.task, args.out), flush=True)


if __name__ == "__main__":
    main()

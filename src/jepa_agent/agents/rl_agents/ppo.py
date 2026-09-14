"""PPO over the batched rope task.

A compact, standard implementation — clipped surrogate, GAE(lambda), a separate
value head, and a state-independent action log-std. There is nothing novel here
on purpose: a baseline's job is to be an honest floor, and a bespoke algorithm
makes it a worse one.

Written out rather than pulled in because the env is batched *inside the
simulator*. ``RopeGoalTask`` already exposes the synchronous ``(num_envs, ...)``
interface PPO consumes, so a third-party trainer would need a gymnasium shim
costing about as much code as this file, plus a dependency and a lock entry.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from jepa_agent.agents.rl_agents.rope_task import RopeGoalTask


@dataclass
class PPOConfig:
    """Defaults are the usual continuous-control PPO settings.

    ``rollout_steps`` is in env steps *per environment*, so one update sees
    ``rollout_steps * num_envs`` transitions. With the batched rope env the
    natural choice is one episode's ``horizon``, which makes every update a whole
    batch of episodes and keeps the advantage estimate free of truncation.
    """

    rollout_steps: int = 20
    total_steps: int = 200_000
    """Env steps in total, counted across all environments."""
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 10
    minibatches: int = 4
    hidden: tuple[int, ...] = (256, 256)
    init_log_std: float = -0.5
    normalise_advantage: bool = True
    seed: int = 0
    device: str | None = None
    log_every: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


def _mlp(sizes: tuple[int, ...], out_dim: int, out_gain: float) -> nn.Sequential:
    """Tanh MLP with orthogonal init — the standard PPO initialisation, where a
    small output gain keeps the initial policy near-deterministic and the initial
    value head near zero."""
    layers: list[nn.Module] = []
    last = sizes[0]
    for size in sizes[1:]:
        linear = nn.Linear(last, size)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = size
    head = nn.Linear(last, out_dim)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


class ActorCritic(nn.Module):
    """Separate policy and value trunks; a state-independent log-std.

    Separate trunks because the value function here is much smoother than the
    policy (it is essentially distance-to-goal), and sharing would let value
    gradients dominate a policy that has barely begun to move the rope.
    """

    def __init__(self, obs_dim: int, action_dim: int, cfg: PPOConfig) -> None:
        super().__init__()
        sizes = (obs_dim, *cfg.hidden)
        self.actor = _mlp(sizes, action_dim, out_gain=0.01)
        self.critic = _mlp(sizes, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(cfg.init_log_std)))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(obs)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        action = dist.sample()
        return action, dist.log_prob(action).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        return (
            dist.log_prob(actions).sum(-1),
            dist.entropy().sum(-1),
            self.critic(obs).squeeze(-1),
        )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(lambda) over ``(T, N)`` tensors; returns (advantages, returns).

    ``dones`` marks the *end* of step ``t``. Episodes here are fixed-horizon
    truncations rather than terminal states, but they are bootstrapped as
    terminal: the rope task has no absorbing state and the horizon is the task's
    own definition, so a truncated return is the quantity being optimised.
    """
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        mask = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae
    return advantages, advantages + values


class PPOTrainer:
    """Drives :class:`RopeGoalTask` with :class:`ActorCritic`."""

    def __init__(self, task: RopeGoalTask, cfg: PPOConfig | None = None) -> None:
        self.task = task
        self.cfg = cfg or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        self.device = torch.device(
            self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.policy = ActorCritic(task.obs_dim, task.action_dim, self.cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.env_steps = 0
        self.updates = 0

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def collect(self, obs: np.ndarray) -> tuple[dict[str, torch.Tensor], np.ndarray, dict]:
        """One rollout of ``rollout_steps`` pushes in every env."""
        cfg, task = self.cfg, self.task
        steps, envs = cfg.rollout_steps, task.num_envs
        buf = {
            "obs": torch.zeros(steps, envs, task.obs_dim, device=self.device),
            "actions": torch.zeros(steps, envs, task.action_dim, device=self.device),
            "logp": torch.zeros(steps, envs, device=self.device),
            "values": torch.zeros(steps, envs, device=self.device),
            "rewards": torch.zeros(steps, envs, device=self.device),
            "dones": torch.zeros(steps, envs, device=self.device),
        }
        stats: dict[str, Any] = {}
        for step in range(steps):
            obs_t = self._tensor(obs)
            action, logp, value = self.policy.act(obs_t)
            next_obs, reward, done, info = task.step(action.cpu().numpy())

            buf["obs"][step] = obs_t
            buf["actions"][step] = action
            buf["logp"][step] = logp
            buf["values"][step] = value
            buf["rewards"][step] = self._tensor(reward)
            buf["dones"][step] = self._tensor(done.astype(np.float32))

            obs = next_obs
            self.env_steps += envs
            if done.all():
                stats = {
                    "success_rate": info["success_rate"],
                    "final_chamfer": float(np.median(info["chamfer"])),
                    # The comparable number: random actions score -0.034 m here.
                    "median_closed": float(np.median(info["closed"])),
                }
                obs = task.reset()
        buf["last_value"] = self.policy.critic(self._tensor(obs)).squeeze(-1)
        return buf, obs, stats

    def update(self, buf: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.cfg
        advantages, returns = compute_gae(
            buf["rewards"],
            buf["values"],
            buf["dones"],
            buf["last_value"],
            cfg.gamma,
            cfg.gae_lambda,
        )
        flat = {
            "obs": buf["obs"].reshape(-1, self.task.obs_dim),
            "actions": buf["actions"].reshape(-1, self.task.action_dim),
            "logp": buf["logp"].reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
        }
        total = flat["obs"].shape[0]
        batch = max(1, total // cfg.minibatches)
        losses: dict[str, float] = {}
        for _ in range(cfg.update_epochs):
            order = torch.randperm(total, device=self.device)
            for start in range(0, total, batch):
                idx = order[start : start + batch]
                adv = flat["advantages"][idx]
                if cfg.normalise_advantage and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                logp, entropy, value = self.policy.evaluate(flat["obs"][idx], flat["actions"][idx])
                ratio = (logp - flat["logp"][idx]).exp()
                policy_loss = -torch.min(
                    ratio * adv, ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef) * adv
                ).mean()
                value_loss = 0.5 * (value - flat["returns"][idx]).pow(2).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                losses = {
                    "policy_loss": policy_loss.detach().item(),
                    "value_loss": value_loss.detach().item(),
                    "entropy": entropy.mean().detach().item(),
                }
        self.updates += 1
        return losses

    def train(self, on_update: Any = None) -> list[dict[str, float]]:
        """Run to ``total_steps``; returns the per-update log."""
        obs = self.task.reset()
        history: list[dict[str, float]] = []
        while self.env_steps < self.cfg.total_steps:
            buf, obs, stats = self.collect(obs)
            entry: dict[str, float] = {
                "env_steps": float(self.env_steps),
                "updates": float(self.updates + 1),
            }
            entry.update(self.update(buf))
            entry.update(stats)
            entry["mean_reward"] = float(buf["rewards"].mean())
            history.append(entry)
            if on_update is not None:
                on_update(entry)
        return history

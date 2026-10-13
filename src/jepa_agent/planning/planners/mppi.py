"""MPPI planner: sampling-based planning over a TD-MPC2 world model.

The planning loop of Hansen et al., "TD-MPC2" (ICLR 2024): sample action
sequences from a Gaussian around a running mean plus trajectories from the
learned policy prior, score each by the model's imagined return (discounted
predicted rewards plus a terminal Q), and refit the mean/std to the
softmax-weighted elites. Goal-conditioned: the reward, Q, and policy heads
receive the encoded goal latent.

Deviations from the original: the planner returns the elite-weighted mean
sequence (deterministic evaluation; the original samples from the elites
during online exploration), and warm-starting arrives through the
:class:`~jepa_agent.agents.planning_agent.PlannerAgent` memo (the unexecuted tail
of the previous plan) rather than an internal shifted mean.
"""

import numpy as np
import torch

from jepa_agent.helpers import move_to_device
from jepa_agent.planning.planners.base import BasePlanner

#: the model surface this planner drives (duck-typed; TDMPC2 satisfies it) — a
#: second consumer contract beside WorldModel; becomes a Protocol once another
#: value-based family exists (docs/design/world-model.md, "Two consumer contracts")
_MODEL_SURFACE = ("encode", "next", "reward_value", "q_value", "pi", "action_bound")


class MPPIPlanner(BasePlanner):
    def __init__(
        self,
        horizon_fs_actions,
        wm,
        objective_fn,
        preprocessor,
        action_spec,
        wandb_run=None,
        num_samples=512,
        num_elites=64,
        num_pi_trajs=24,
        iterations=6,
        temperature=0.5,
        min_std=0.05,
        max_std=2.0,
        discount=0.99,
        raw_action_low=None,
        raw_action_high=None,
    ):
        super().__init__(
            wm,
            objective_fn,
            preprocessor,
            action_spec,
            wandb_run,
            raw_action_low=raw_action_low,
            raw_action_high=raw_action_high,
        )
        missing = [name for name in _MODEL_SURFACE if not hasattr(wm, name)]
        if missing:
            raise TypeError(
                f"MPPI plans over a TD-MPC2-style model; {type(wm).__name__} lacks {missing}"
            )
        if discount is None:
            # the shipped config says `discount: null`, meaning "the checkpoint's training
            # discount"; only the planning runner (fill_planner_discount) resolves that
            raise ValueError(
                "MPPI needs a discount: planner.discount is null, which run_planning fills "
                "from the checkpoint meta; when building the planner directly pass a number"
            )
        self.horizon_fs_actions = horizon_fs_actions
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_pi_trajs = num_pi_trajs
        self.iterations = iterations
        self.temperature = temperature
        self.min_std = min_std
        self.max_std = max_std
        self.discount = discount
        self.action_scale = float(getattr(wm, "action_scale", 1.0))
        if self.action_bounds is not None and (
            not np.isfinite(self.action_scale) or self.action_scale <= 0
        ):
            raise ValueError("action_scale must be finite and positive")

    @torch.no_grad()
    def _estimate_value(
        self, z: torch.Tensor, actions: torch.Tensor, z_goal: torch.Tensor
    ) -> torch.Tensor:
        """Imagined return of (M, H, A) action sequences from latents (M, L):
        discounted predicted rewards plus a terminal Q under the policy prior."""
        value, discount = torch.zeros(z.shape[0], device=z.device), 1.0
        for t in range(actions.shape[1]):
            value = value + discount * self.wm.reward_value(z, actions[:, t], z_goal)
            z = self.wm.next(z, actions[:, t])
            discount = discount * self.discount
        terminal_action, _ = self.wm.pi(z, z_goal)
        terminal_action = self._clamp_actions(terminal_action, self.action_scale)
        value = value + discount * self.wm.q_value(z, terminal_action, z_goal, reduce="mean")
        return value.nan_to_num(0)

    @torch.no_grad()
    def _pi_trajectories(self, z: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """(B, num_pi_trajs, H, A) action sequences rolled out under the prior."""
        b = z.shape[0]
        z = z.repeat_interleave(self.num_pi_trajs, dim=0)
        zg = z_goal.repeat_interleave(self.num_pi_trajs, dim=0)
        actions = []
        for _ in range(self.horizon_fs_actions):
            action, _ = self.wm.pi(z, zg)
            action = self._clamp_actions(action, self.action_scale)
            actions.append(action)
            z = self.wm.next(z, action)
        return torch.stack(actions, dim=1).view(b, self.num_pi_trajs, self.horizon_fs_actions, -1)

    @torch.no_grad()
    def plan(self, context, goal, warm_start=None, step=None):
        self._begin_plan(step)
        obs_0 = self._context_obs(context)
        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(obs_0), self.device)
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(self._goal_obs(goal)), self.device
        )
        z0 = self.wm.encode(trans_obs_0).flatten(2)[:, 0]  # (B, L): one token per frame
        zg = self.wm.encode(trans_obs_g).flatten(2)[:, 0]
        b, horizon, action_dim = z0.shape[0], self.horizon_fs_actions, self.action_dim
        bound = self.wm.action_bound
        # the model's action units: fs actions / action_scale (1 unless the model rescales)
        scale = float(getattr(self.wm, "action_scale", 1.0))

        mean = torch.zeros(b, horizon, action_dim, device=self.device)
        if warm_start is not None:
            t = min(warm_start.shape[1], horizon)
            mean[:, :t] = warm_start[:, :t].to(self.device) / scale
        std = torch.full_like(mean, self.max_std)

        # policy-prior trajectories occupy part of the sample budget (the
        # original's convention: num_samples is the total candidate count)
        pi_actions = (
            self._pi_trajectories(z0, zg).clamp(-bound, bound) if self.num_pi_trajs else None
        )
        num_gauss = self.num_samples - (self.num_pi_trajs if pi_actions is not None else 0)
        if num_gauss <= 0:
            raise ValueError(f"num_pi_trajs={self.num_pi_trajs} must be < num_samples")
        z0_flat = z0.repeat_interleave(self.num_samples, dim=0)
        zg_flat = zg.repeat_interleave(self.num_samples, dim=0)

        for i in range(self.iterations):
            noise = torch.randn(b, num_gauss, horizon, action_dim, device=self.device)
            samples = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-bound, bound)
            if pi_actions is not None:
                samples = torch.cat([samples, pi_actions], dim=1)  # (B, num_samples, H, A)

            samples = self._clamp_actions(samples, scale)
            values = self._estimate_value(
                z0_flat, samples.view(b * self.num_samples, horizon, action_dim), zg_flat
            ).view(b, self.num_samples)

            elite_values, elite_idx = values.topk(self.num_elites, dim=1)
            gather_idx = elite_idx.view(b, self.num_elites, 1, 1).expand(
                -1, -1, horizon, action_dim
            )
            elites = samples.gather(1, gather_idx)  # (B, num_elites, H, A)

            # temperature is a sharpness multiplier, as in the original
            weights = torch.softmax(
                self.temperature * (elite_values - elite_values.max(dim=1, keepdim=True).values),
                dim=1,
            ).view(b, self.num_elites, 1, 1)
            mean = self._clamp_actions((weights * elites).sum(dim=1), scale)
            std = (
                ((weights * (elites - mean.unsqueeze(1)).pow(2)).sum(dim=1))
                .sqrt()
                .clamp(self.min_std, self.max_std)
            )
            self.wandb_run.log(
                {f"{self.logging_prefix}/value": elite_values.mean().item(), "step": i + 1}
            )

        return self._clamp_actions(mean.clamp(-bound, bound) * scale), np.full(b, np.inf)

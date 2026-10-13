"""Gradient-descent planner: optimizes an action sequence through the frozen
world model with backprop, from noise or a warm start.

Action bounds are opt-in to preserve reference parity (docs/tbd.md #2)."""

import numpy as np
import torch
from tqdm import tqdm

from jepa_agent.helpers import move_to_device
from jepa_agent.planning.planners.base import BasePlanner


class GDPlanner(BasePlanner):
    def __init__(
        self,
        horizon_fs_actions,
        action_noise,
        sample_type,
        lr,
        opt_steps,
        wm,
        objective_fn,
        preprocessor,
        action_spec,
        wandb_run=None,
        optimizer="adam",
        use_cosine_scheduler=True,
        scheduler_eta_min=0.0,
        adamw_weight_decay=0.01,
        precision="fp32",
        compile=False,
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
        self.horizon_fs_actions = horizon_fs_actions
        self.action_noise = action_noise
        self.sample_type = sample_type
        self.lr = lr
        self.opt_steps = opt_steps
        self.optimizer_name = str(optimizer).lower()
        self.use_cosine_scheduler = use_cosine_scheduler
        self.scheduler_eta_min = scheduler_eta_min
        self.adamw_weight_decay = adamw_weight_decay
        # precision first: bf16-full casts the model in place, and compile should trace
        # the model as it will run
        self._init_acceleration(precision=precision)
        self._init_compile(compile=compile)

    def init_actions(self, n_evals, warm_start=None):
        """Initialize, extend, or truncate actions to (b, horizon_fs_actions,
        action_dim) — an oversized warm start (e.g. debug_dset_init's
        goal-length gt_actions) keeps its near-term prefix."""
        actions = warm_start if warm_start is not None else torch.zeros(n_evals, 0, self.action_dim)
        actions = actions[:, : self.horizon_fs_actions]
        remaining_t = self.horizon_fs_actions - actions.shape[1]
        if remaining_t > 0:
            if self.sample_type == "randn":
                new_actions = torch.randn(n_evals, remaining_t, self.action_dim)
            elif self.sample_type == "zero":  # the env NO-OP in model currency
                new_actions = self.action_spec.fs_noop.repeat(n_evals, remaining_t, 1)
            else:
                raise ValueError(
                    f"Invalid sample_type: {self.sample_type!r}. Expected 'zero' or 'randn'."
                )
            actions = torch.cat([actions, new_actions.to(actions.device)], dim=1)
        return actions

    def get_action_optimizer(self, actions):
        if self.optimizer_name == "sgd":
            return torch.optim.SGD([actions], lr=self.lr)
        if self.optimizer_name == "adam":
            return torch.optim.Adam([actions], lr=self.lr)
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW([actions], lr=self.lr, weight_decay=self.adamw_weight_decay)
        raise ValueError(
            f"Invalid optimizer name: {self.optimizer_name}. Expected one of: sgd, adam, adamw."
        )

    def get_scheduler(self, optimizer):
        if self.use_cosine_scheduler:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.opt_steps,
                eta_min=self.scheduler_eta_min,
            )
        return None

    def plan(self, context, goal, warm_start=None, step=None):
        self._refresh_full_cast()
        self._begin_plan(step)
        obs_0 = self._context_obs(context)
        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(obs_0), self.device)
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(self._goal_obs(goal)), self.device
        )
        with torch.no_grad():
            # See cem.py: the goal is cast on the way in and its latents come back
            # to fp32, so the objective compares fp32 against fp32.
            # fp32 inline rather than _fp32(): that helper's signature admits None,
            # and the goal latents are indexed downstream as concrete tensors.
            _zg = self.wm.encoder.split(self.wm.encode(self._cast_in(trans_obs_g)))
            z_obs_g = {k: v.float() for k, v in _zg.items() if v is not None}
            # Encode the starting frames once. They do not change across the
            # descent, so the loop below was re-encoding the same pixels on
            # every one of opt_steps iterations. Only the actions are optimised,
            # so no gradient flows back through this encode.
            # Same treatment as the goal: cast in under the full cast, no autocast.
            z_obs_0 = self.wm.encode(self._cast_in(trans_obs_0))

        n_evals = next(iter(obs_0.values())).shape[0]
        actions = self.init_actions(n_evals, warm_start).to(self.device)
        actions = self._clamp_actions(actions)
        actions.requires_grad = True
        optimizer = self.get_action_optimizer(actions)
        scheduler = self.get_scheduler(optimizer)

        for i in tqdm(range(self.opt_steps)):
            optimizer.zero_grad()
            with self._amp():
                # `actions` stays an fp32 leaf: Adam's moments and the parameter
                # update run fp32, and only a differentiable bf16 COPY enters the
                # rollout. Gradients flow back through that cast to the fp32 leaf.
                # The fp32 action tensor and its optimiser state are small beside
                # the rollout activations, so keeping them does not defeat the
                # memory saving -- casting the leaf itself would put the optimiser
                # in bf16 for no gain.
                i_z_obses = self.wm.encoder.split(
                    self.wm.rollout_from_z(
                        z=z_obs_0, act=self._cast_in(actions), predictor=self.predictor
                    )
                )
            # Objective arithmetic in fp32. The latents are already bf16-rounded, so
            # this cannot undo their error or keep the descent direction unchanged;
            # it keeps the loss and its reduction off bf16. .float() stays
            # differentiable, so backward() is unaffected.
            loss = self.objective_fn(self._fp32(i_z_obses), z_obs_g, step=step)  # (n_evals,)
            total_loss = loss.mean() * n_evals  # loss for each eval is independent
            total_loss.backward()
            optimizer.step()
            if self.action_bounds is not None:
                with torch.no_grad():
                    actions.copy_(self._clamp_actions(actions))
            if scheduler is not None:
                scheduler.step()
            with torch.no_grad():
                actions += torch.randn_like(actions) * self.action_noise  # Add Gaussian noise
                if self.action_bounds is not None:
                    actions.copy_(self._clamp_actions(actions))

            self.wandb_run.log({f"{self.logging_prefix}/loss": total_loss.item(), "step": i + 1})
        return actions, np.full(n_evals, np.inf)

"""Cross-entropy-method planner: samples action sequences around a running mean,
refits the mean/std to the top-k under the objective.

Action bounds are opt-in to preserve reference parity (docs/tbd.md #2)."""

import numpy as np
import torch
from einops import repeat
from tqdm import tqdm

from jepa_agent.helpers import move_to_device
from jepa_agent.planning.planners.base import BasePlanner


class CEMPlanner(BasePlanner):
    def __init__(
        self,
        horizon_fs_actions,
        topk,
        num_samples,
        var_scale,
        opt_steps,
        wm,
        objective_fn,
        preprocessor,
        action_spec,
        wandb_run=None,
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
        self.topk = topk
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.opt_steps = opt_steps
        # precision first: bf16-full casts the model in place, and compile should trace
        # the model as it will run
        self._init_acceleration(precision=precision)
        self._init_compile(compile=compile)

    def init_mu_sigma(self, n_evals, warm_start=None):
        """warm_start: (B, T, action_dim); truncated to horizon_fs_actions when
        longer (e.g. debug_dset_init's goal-length gt_actions). mu/sigma could
        depend on the current obs; for now only the batch size does."""
        sigma = self.var_scale * torch.ones([n_evals, self.horizon_fs_actions, self.action_dim])
        mu = warm_start if warm_start is not None else torch.zeros(n_evals, 0, self.action_dim)
        mu = mu[:, : self.horizon_fs_actions]
        remaining_t = self.horizon_fs_actions - mu.shape[1]
        if remaining_t > 0:
            new_mu = torch.zeros(n_evals, remaining_t, self.action_dim)
            mu = torch.cat([mu, new_mu.to(mu.device)], dim=1)
        return mu, sigma

    def plan(self, context, goal, warm_start=None, step=None):
        self._refresh_full_cast()
        self._begin_plan(step)
        obs_0 = self._context_obs(context)
        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(obs_0), self.device)
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(self._goal_obs(goal)), self.device
        )
        with torch.no_grad():
            # Cast the goal input too. Not for dtype compatibility -- encode runs
            # once -- but because under the full cast the model is bf16 and an fp32
            # input would force a cast per call anyway. Goal latents go back to
            # fp32 immediately: the objective compares against them, so leaving
            # them bf16 would put the comparison in bf16 however carefully the
            # predicted side is cast.
            # fp32 inline rather than _fp32(): that helper's signature admits None,
            # and the goal latents are indexed downstream as concrete tensors.
            _zg = self.wm.encoder.split(self.wm.encode(self._cast_in(trans_obs_g)))
            z_obs_g = {k: v.float() for k, v in _zg.items() if v is not None}
            # Encode the starting frames once for the whole plan. Every candidate
            # in every search round starts from the same frame, so the loop below
            # was re-encoding identical pixels opt_steps x n_evals times. Repeat
            # the latent instead; the encoder is the expensive part.
            # Same treatment as the goal: cast in under the full cast, no autocast --
            # this encode runs once per plan, outside the rollout.
            z_obs_0 = self.wm.encode(self._cast_in(trans_obs_0))

        n_evals = next(iter(obs_0.values())).shape[0]
        mu, sigma = self.init_mu_sigma(n_evals, warm_start)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        mu = self._clamp_actions(mu)

        for i in tqdm(range(self.opt_steps)):
            # optimize individual instances
            losses = []
            for traj in range(n_evals):
                cur_z_obs_0 = repeat(
                    z_obs_0[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples
                )
                cur_z_obs_g = {
                    key: repeat(arr[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples)
                    for key, arr in z_obs_g.items()
                }
                action = (
                    torch.randn(self.num_samples, self.horizon_fs_actions, self.action_dim).to(
                        self.device
                    )
                    * sigma[traj]
                    + mu[traj]
                )
                action[0] = mu[traj]  # optional: make the first one mu itself
                action = self._clamp_actions(action)
                with torch.no_grad(), self._amp():
                    i_z_obses = self.wm.encoder.split(
                        self.wm.rollout_from_z(
                            z=cur_z_obs_0, act=self._cast_in(action), predictor=self.predictor
                        )
                    )

                # Objective arithmetic in fp32, and OUTSIDE the autocast region
                # above -- inside it, autocast could downcast eligible objective ops
                # even with fp32 inputs. Both sides are fp32: predicted latents here,
                # goal latents at the encode. This does not undo the rounding the
                # latents already carry, so a near-tie can still swap; what it buys
                # is that the reduction and the top-k ranking are not themselves bf16.
                loss = self.objective_fn(self._fp32(i_z_obses), cur_z_obs_g, step=step)
                assert loss.dtype == torch.float32, f"ranking scores are {loss.dtype}, not fp32"
                topk_idx = torch.argsort(loss)[: self.topk]
                topk_action = action[topk_idx]
                losses.append(loss[topk_idx[0]].item())
                mu[traj] = self._clamp_actions(topk_action.mean(dim=0))
                sigma[traj] = topk_action.std(dim=0)

            self.wandb_run.log({f"{self.logging_prefix}/loss": np.mean(losses), "step": i + 1})

        return mu, np.full(n_evals, np.inf)

"""MPC planner: replans with a sub-planner, executes a prefix in the env, and
feeds the observed outcome back as the next initial condition.

The sub-planner arrives as a config node with a real ``_target_``; the outer
planner must be instantiated with ``_recursive_: false`` so this class can
instantiate the sub-planner itself with the shared model/evaluator wiring.
"""

import logging
import time
from typing import Any

import hydra
import numpy as np
import torch
from einops import rearrange

from jepa_agent.data.trajdict import slice_trajdict_with_t
from jepa_agent.planning.planners.base import BasePlanner

log = logging.getLogger(__name__)


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class MPCPlanner(BasePlanner):
    """An online planner, so feedback from the env is allowed."""

    def __init__(
        self,
        max_iter,
        n_taken_actions,
        sub_planner,
        wm,
        env,  # for online exec
        action_dim,
        objective_fn,
        preprocessor,
        evaluator,
        wandb_run=None,
        logging_prefix="mpc",
        log_filename="logs.json",
        reuse_actions=True,
        **kwargs,
    ):
        super().__init__(
            wm,
            action_dim,
            objective_fn,
            preprocessor,
            evaluator,
            wandb_run,
            log_filename,
        )
        self.env = env
        self.max_iter = np.inf if max_iter is None else max_iter
        self.n_taken_actions = n_taken_actions
        self.logging_prefix = logging_prefix
        # Warm-start each replan from the unexecuted tail of the previous plan.
        self.reuse_actions = reuse_actions
        # Appended to per-iter names, e.g. "_s3" when a subclass runs per-sample sub-plans.
        self.plan_suffix = ""
        self.sub_planner = hydra.utils.instantiate(
            sub_planner,
            wm=self.wm,
            action_dim=self.action_dim,
            objective_fn=self.objective_fn,
            preprocessor=self.preprocessor,
            evaluator=self.evaluator,  # evaluator is shared for mpc and sub_planner
            wandb_run=self.wandb_run,
            log_filename=None,
        )
        self.is_success: Any = None
        self.action_len: Any = None  # keep track of the step each traj reaches success
        # Not used by the loop itself; the session assigns the goal horizon (in
        # model steps) here, mirroring the flat planners.
        self.horizon: int | None = None
        self.iter = 0
        self.planned_actions = []
        self.t_plan_s = 0.0  # wall-clock seconds of the latest sub-planner call

    def _apply_success_mask(self, actions):
        """Replace actions of already-successful trajectories with the env zero action."""
        device = actions.device
        mask = torch.tensor(self.is_success).bool()
        actions[mask] = 0
        masked_actions = rearrange(
            actions[mask], "... (f d) -> ... f d", f=self.evaluator.frameskip
        )
        masked_actions = self.preprocessor.normalize_actions(masked_actions.cpu())
        masked_actions = rearrange(masked_actions, "... f d -> ... (f d)")
        actions[mask] = masked_actions.to(device)
        return actions

    def _post_env_feedback(self, taken_actions, e_obses):
        """Hook after each env rollout; subclasses may adapt the model here.
        Returns an optional dict of extra logs for this iteration."""
        return None

    def plan(self, obs_0, obs_g, actions=None, step=None):
        """
        actions is NOT used
        Returns:
            actions: (B, T, action_dim) torch.Tensor
        """
        n_evals = obs_0["visual"].shape[0]
        self.is_success = np.zeros(n_evals, dtype=bool)
        self.action_len = np.full(n_evals, np.inf)
        self.iter = 0
        self.planned_actions = []
        init_obs_0, init_state_0 = self.evaluator.get_init_cond()

        cur_obs_0 = obs_0
        memo_actions = None
        while not np.all(self.is_success) and self.iter < self.max_iter:
            self.sub_planner.logging_prefix = f"plan_{self.iter}{self.plan_suffix}"
            _cuda_sync()
            t0 = time.perf_counter()
            actions, _ = self.sub_planner.plan(
                obs_0=cur_obs_0,
                obs_g=obs_g,
                actions=memo_actions,
                step=self.iter,
            )  # (b, t, act_dim)
            _cuda_sync()
            self.t_plan_s = time.perf_counter() - t0
            taken_actions = actions.detach()[:, : self.n_taken_actions]
            self._apply_success_mask(taken_actions)
            memo_actions = (
                actions.detach()[:, self.n_taken_actions :] if self.reuse_actions else None
            )
            self.planned_actions.append(taken_actions)

            log.info("MPC iter %d eval -------", self.iter)
            action_so_far = torch.cat(self.planned_actions, dim=1)
            self.evaluator.assign_init_cond(
                obs_0=init_obs_0,
                state_0=init_state_0,
            )
            logs, successes, e_obses, e_states = self.evaluator.eval_actions(
                action_so_far,
                self.action_len,
                filename=f"plan{self.iter}{self.plan_suffix}",
                save_video=True,
            )
            new_successes = successes & ~self.is_success  # Identify new successes
            self.is_success = self.is_success | successes  # Update overall success status
            self.action_len[new_successes] = (
                self.iter + 1
            ) * self.n_taken_actions  # Update only for the newly successful trajectories

            log.info("is_success: %s", self.is_success)
            extra_logs = self._post_env_feedback(taken_actions, e_obses)
            logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
            logs.update({"step": self.iter + 1, **(extra_logs or {})})
            self.wandb_run.log(logs)
            self.dump_logs(logs)

            # update evaluator's init conditions with new env feedback
            e_final_obs = slice_trajdict_with_t(e_obses, start_idx=-1)
            cur_obs_0 = e_final_obs
            e_final_state = e_states[:, -1]
            self.evaluator.assign_init_cond(
                obs_0=e_final_obs,
                state_0=e_final_state,
            )
            self.iter += 1

        planned_actions = torch.cat(self.planned_actions, dim=1)
        self.evaluator.assign_init_cond(
            obs_0=init_obs_0,
            state_0=init_state_0,
        )

        return planned_actions, self.action_len

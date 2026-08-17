"""PlanningSession: wires model, dataset stats, env, goals, evaluator, and
planner together and runs one planning evaluation.

Paths (``logs.json``, ``plan_targets.pkl``, plot/video files) are relative to
the current working directory; entry points are expected to chdir into their
run directory (hydra's default job behavior).
"""

import copy
import json
import logging
from collections.abc import Mapping
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.vector import VectorAgentEnv
from jepa_agent.planning.evaluator import PlanEvaluator
from jepa_agent.planning.planners.base import NullRun, RunLogger
from jepa_agent.planning.tasks import GoalContext, prepare_targets

log = logging.getLogger(__name__)

#: viz badge colors per planner arm
_TAG_COLOR_ADAPTIVE = (214, 58, 46)  # red: test-time adaptation
_TAG_COLOR_FROZEN = (44, 96, 206)  # blue: frozen model


class PlanningSession:
    """One planning evaluation: goals -> evaluator -> planner -> final metrics.

    Args:
        cfg: plan config mapping with keys ``seed``, ``n_evals``, ``goal_source``,
            ``goal_H``, ``planner`` (node with ``_target_``), ``objective`` (node
            with ``_target_``), ``n_plot_samples``, and optional ``decode_for_viz``,
            ``debug_dset_init``, ``goal_file_path``, ``segments_path``,
            ``env_kwargs_override``.
        dset: dataset (or stats stub) providing normalization stats + transform.
        env: vectorized eval env with ``n_evals`` member envs.
    """

    def _env_steps_to_fs_actions(self, n_env_steps: int, key: str) -> int:
        """Convert an env-step config count to frameskip actions, exactly.
        A remainder means the config is in the wrong unit (or incompatible
        with this model's frameskip) — fail loudly, never silently floor."""
        if n_env_steps % self.frameskip:
            raise ValueError(
                f"{key}={n_env_steps} env steps is not divisible by frameskip={self.frameskip}"
            )
        return n_env_steps // self.frameskip

    def __init__(
        self,
        cfg: Mapping[str, Any] | DictConfig,
        wm: Any,  # structurally a WorldModel; dummies allowed in tests
        dset: Any,
        env: VectorAgentEnv,
        env_name: str,
        frameskip: int,
        wandb_run: RunLogger | None = None,
    ) -> None:
        if isinstance(cfg, DictConfig):
            cfg = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
        self.cfg = dict(cfg)
        self.wm = wm
        self.dset = dset
        self.env = env
        self.env_name = env_name
        self.frameskip = frameskip
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        self.device = next(wm.parameters()).device

        # have different seeds for each planning instance
        self.eval_seed = [self.cfg["seed"] * n + 1 for n in range(self.cfg["n_evals"])]
        log.info("eval_seed: %s", self.eval_seed)
        self.n_evals = self.cfg["n_evals"]
        self.goal_source = self.cfg["goal_source"]
        self.action_dim = self.dset.action_dim * self.frameskip
        self.debug_dset_init = bool(self.cfg.get("debug_dset_init", False))

        objective_fn = hydra.utils.call(self.cfg["objective"])

        self.preprocessor = Preprocessor(
            action_mean=self.dset.action_mean,
            action_std=self.dset.action_std,
            state_mean=self.dset.state_mean,
            state_std=self.dset.state_std,
            proprio_mean=self.dset.proprio_mean,
            proprio_std=self.dset.proprio_std,
            transform=self.dset.transform,
        )

        self.targets = prepare_targets(
            self.goal_source,
            GoalContext(
                dset=self.dset,
                env=self.env,
                env_name=self.env_name,
                preprocessor=self.preprocessor,
                eval_seed=self.eval_seed,
                n_evals=self.n_evals,
                goal_H=self.cfg["goal_H"],
                frameskip=self.frameskip,
                seed=self.cfg["seed"],
                goal_file_path=self.cfg.get("goal_file_path"),
                segments_path=self.cfg.get("segments_path"),
                env_kwargs_override=self.cfg.get("env_kwargs_override") or {},
            ),
        )
        self.goal_H = self.targets.goal_H

        self.evaluator = PlanEvaluator(
            obs_0=self.targets.obs_0,
            obs_g=self.targets.obs_g,
            state_0=self.targets.state_0,
            state_g=self.targets.state_g,
            env=self.env,
            wm=self.wm,
            frameskip=self.frameskip,
            seed=self.eval_seed,
            preprocessor=self.preprocessor,
            n_plot_samples=self.cfg["n_plot_samples"],
            decode_for_viz=self.cfg.get("decode_for_viz", True),
        )

        # Planner horizons/config are in env steps; the model plans at the
        # frameskip stride, so divide them down before instantiation.
        self.goal_H_model_steps = self.goal_H // self.frameskip
        self.log_filename = "logs.json"  # planner and final eval logs are dumped here
        planner_cfg = copy.deepcopy(self.cfg["planner"])
        if "n_taken_actions" in planner_cfg:
            planner_cfg["n_taken_actions"] = self._env_steps_to_fs_actions(
                planner_cfg["n_taken_actions"], "planner.n_taken_actions"
            )
        if "sub_planner" in planner_cfg and "horizon" in planner_cfg["sub_planner"]:
            planner_cfg["sub_planner"]["horizon"] = self._env_steps_to_fs_actions(
                planner_cfg["sub_planner"]["horizon"], "planner.sub_planner.horizon"
            )
        elif "horizon" in planner_cfg:
            planner_cfg["horizon"] = self._env_steps_to_fs_actions(
                planner_cfg["horizon"], "planner.horizon"
            )
        # _recursive_=False: an MPC planner's sub_planner node must reach it as
        # config so it can inject the shared wm/evaluator wiring itself.
        self.planner = hydra.utils.instantiate(
            planner_cfg,
            wm=self.wm,
            env=self.env,  # only used by MPC planners
            action_dim=self.action_dim,
            objective_fn=objective_fn,
            preprocessor=self.preprocessor,
            evaluator=self.evaluator,
            wandb_run=self.wandb_run,
            log_filename=self.log_filename,
            _recursive_=False,
        )
        self.planner.horizon = self.goal_H_model_steps

        from jepa_agent.planning.adajepa.mpc import AdaJEPAMPCPlanner

        self.evaluator.viz_tag_color = (
            _TAG_COLOR_ADAPTIVE
            if isinstance(self.planner, AdaJEPAMPCPlanner)
            else _TAG_COLOR_FROZEN
        )

        self.targets.save("plan_targets.pkl")
        log.info("Dumped plan targets to plan_targets.pkl")

    def perform_planning(self) -> dict[str, Any]:
        actions_init = self.targets.gt_actions if self.debug_dset_init else None
        actions, action_len = self.planner.plan(
            obs_0=self.targets.obs_0,
            obs_g=self.targets.obs_g,
            actions=actions_init,
        )
        logs, _successes, _, _ = self.evaluator.eval_actions(
            actions.detach(), action_len, save_video=True, filename="output_final"
        )
        logs = {f"final_eval/{k}": v for k, v in logs.items()}
        self.wandb_run.log(logs)
        logs_entry = {
            key: (value.item() if isinstance(value, np.float32 | np.int32 | np.int64) else value)
            for key, value in logs.items()
        }
        with open(self.log_filename, "a") as file:
            file.write(json.dumps(logs_entry) + "\n")
        return logs

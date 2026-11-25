"""PlanningSession: wires model, dataset stats, env, tasks, and agent together
and runs one planning evaluation.

The session is the evaluation layer of docs/design/agents.md: it samples the
task set, resets the env and hands the episode its tasks, calls the stateless
driver :func:`~jepa_agent.agents.episode.run_episode`, and summarizes the
episodes from their ledgers (:mod:`jepa_agent.planning.report`) — per-replan
records on disk, final metrics, plots, and videos. Nothing is re-executed.
The per-sample protocol (``agent.per_sample``, the AdaJEPA paper evaluation)
runs batch-1 episodes over the member envs (``sub_env``) so each trajectory adapts
independently; the batched protocol runs one episode over the full vector env.

Paths (``logs.json``, ``task_spec.npz``, plot/video files) are relative to
the current working directory; entry points are expected to chdir into their
run directory (hydra's default job behavior).
"""

import contextlib
import copy
import csv
import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.agents.adajepa import AdaJEPAAdaptation
from jepa_agent.agents.base import ObsGoal
from jepa_agent.agents.episode import BatchEpisode, SuccessCheck, run_episode
from jepa_agent.agents.planning_agent import PlannerAgent
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.traj_dataset import TrajDataset
from jepa_agent.envs.core import ObsDict
from jepa_agent.envs.vector import SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.logging import NullRun, RunLogger
from jepa_agent.models.base import WorldModel
from jepa_agent.planning.report import save_episodes, save_latents, save_video, summarize
from jepa_agent.planning.tasks import TaskContext, prepare_task_spec

log = logging.getLogger(__name__)

#: viz badge colors per agent arm
_TAG_COLOR_ADAPTIVE = (214, 58, 46)  # red: test-time adaptation
_TAG_COLOR_FROZEN = (44, 96, 206)  # blue: frozen model


def _as_frame(obs: ObsDict) -> ObsDict:
    """A reset's ``(B, ...)`` observation as the episode's ``(B, 1, ...)`` first frame."""
    return {key: np.asarray(value)[:, None] for key, value in obs.items()}


def _floors(mapping: Any) -> dict[str, float]:
    """A config's ``{measure: minimum}`` mapping as plain floats; ``None`` -> empty."""
    return {str(name): float(value) for name, value in (mapping or {}).items()}


class PlanningSession:
    """One planning evaluation: tasks -> reset -> run_episode -> metrics.

    Args:
        cfg: plan config mapping with keys ``seed``, ``n_evals``, ``task_source``,
            ``goal_H``, ``max_replans``, ``agent`` (mapping: ``n_taken_env_steps``,
            ``per_sample``, ``reuse_actions``, ``adapt``), ``planner`` (flat GD/CEM
            node with ``_target_`` and ``horizon_env_steps``), ``objective`` (node
            with ``_target_``), ``n_plot_samples``, and optional ``decode_for_viz``,
            ``save_latents``, ``save_episodes``, ``debug_dset_init``, ``task_spec_path``,
            ``segments_path``, ``env_kwargs_override``.
        dset: dataset (or stats stub) providing normalization stats + transform.
        env: vectorized eval env with ``n_evals`` member envs; the per-sample
            protocol additionally needs ``sub_env`` (``SyncVectorAgentEnv``).
    """

    def __init__(
        self,
        cfg: Mapping[str, Any] | DictConfig,
        wm: WorldModel,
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
        # TODO(#31): rename to run_logger — the type is RunLogger, often a NullRun.
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        # success points arrive between the planners' own logs: plot them
        # against the replan number they carry, not wandb's call counter
        self.wandb_run.define_metric("mpc/success_rate", step_metric="step")
        self.device = next(wm.parameters()).device

        # have different seeds for each planning instance
        self.eval_seed = [self.cfg["seed"] * n + 1 for n in range(self.cfg["n_evals"])]
        log.info("eval_seed: %s", self.eval_seed)
        self.n_evals = self.cfg["n_evals"]
        self.task_source = self.cfg["task_source"]
        self.debug_dset_init = bool(self.cfg.get("debug_dset_init", False))

        # The single model <-> env action converter; also owns the exact
        # env-step -> fs-action count conversions for the config keys below.
        # an egocentric PointMaze collection records its env contract and action range
        manifest = getattr(self.dset, "manifest", None)
        ego_collection = isinstance(manifest, dict) and manifest.get("view") == "egocentric"
        self.action_spec = ActionSpaceSpec(
            frameskip=frameskip,
            env_action_dim=int(self.dset.action_dim),
            action_mean=np.asarray(self.dset.action_mean),
            action_std=np.asarray(self.dset.action_std),
        )
        if ego_collection:
            from jepa_agent.envs.pointmaze.manifest import validate_environment

            for index in range(self.env.num_envs):
                member: Any = self.env.sub_env(index)
                while hasattr(member, "env"):
                    member = member.env
                validate_environment(self.dset.manifest, member)
        self.action_dim = self.action_spec.action_dim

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

        self.task_spec = prepare_task_spec(
            self.task_source,
            TaskContext(
                dset=self.dset if isinstance(self.dset, TrajDataset) else None,
                env=self.env,
                env_name=self.env_name,
                preprocessor=self.preprocessor,
                eval_seed=self.eval_seed,
                n_evals=self.n_evals,
                goal_H=self.cfg["goal_H"],
                min_goal_distance=self.cfg.get("min_goal_distance") or 0.0,
                frameskip=self.frameskip,
                seed=self.cfg["seed"],
                task_spec_path=self.cfg.get("task_spec_path"),
                segments_path=self.cfg.get("segments_path"),
                env_kwargs_override=self.cfg.get("env_kwargs_override") or {},
                min_start_measures=_floors(self.cfg.get("min_start_measures")),
                min_mean_measures=_floors(self.cfg.get("min_mean_measures")),
            ),
        )
        self.goal_H = self.task_spec.goal_H

        self.n_plot_samples = int(self.cfg["n_plot_samples"])
        self.decode_for_viz = bool(self.cfg.get("decode_for_viz", True))
        self.save_latents = bool(self.cfg.get("save_latents", True))
        # every episode's executed actions and verdicts (episodes.npz): small,
        # and enough to replay the run without planning again
        self.save_episodes = bool(self.cfg.get("save_episodes", True))
        # env-stride frames are only needed for the video / latent artifacts
        self.keep_env_stride_frames = self.n_plot_samples > 0

        self.log_filename = "logs.json"  # per-step and final eval logs are dumped here
        self.per_iter_filename = "per_iter_logs.json"  # one record per executed replan
        self.max_replans = int(self.cfg["max_replans"])
        # where in an executed block success counts: its end state (the DINO-WM
        # protocol, default) or any env step of it (jepa_agent.agents.episode)
        self.success_check = SuccessCheck(self.cfg.get("success_check", SuccessCheck.BLOCK_END))

        # Planner horizon config is in env steps; the model plans at the
        # frameskip stride, so divide it down (exactly) before instantiation.
        # Flat planners are pure optimizers: wm + objective + preprocessor +
        # action_spec — no evaluator, no env (docs/design/agents.md).
        planner_cfg = copy.deepcopy(self.cfg["planner"])
        planner_cfg.pop("name", None)  # config-group label, not a constructor arg
        horizon_env_steps = planner_cfg.pop("horizon_env_steps", None)
        if horizon_env_steps is None:
            horizon_env_steps = self.goal_H  # plan the full task horizon
        planner_cfg["horizon_fs_actions"] = self.action_spec.to_fs_count(
            int(horizon_env_steps), "planner.horizon_env_steps"
        )
        raw_low, raw_high = self.cfg.get("raw_action_low"), self.cfg.get("raw_action_high")
        if raw_low is None and raw_high is None and ego_collection:
            # an egocentric collection records its action range: plan inside it
            raw_low, raw_high = self.dset.action_low.tolist(), self.dset.action_high.tolist()
        if raw_low is not None or raw_high is not None:
            planner_cfg["raw_action_low"] = raw_low
            planner_cfg["raw_action_high"] = raw_high
        # _partial_: action_spec is a dataclass, which hydra would otherwise
        # re-wrap as a structured config (losing its properties and methods).
        self.planner = hydra.utils.instantiate(
            planner_cfg,
            wm=self.wm,
            objective_fn=objective_fn,
            preprocessor=self.preprocessor,
            wandb_run=self.wandb_run,
            _partial_=True,
        )(action_spec=self.action_spec)

        agent_cfg = dict(self.cfg["agent"])
        n_taken_env_steps = agent_cfg.get("n_taken_env_steps")
        n_taken_fs_actions = (
            planner_cfg["horizon_fs_actions"]  # null -> execute the full planned horizon
            if n_taken_env_steps is None
            else self.action_spec.to_fs_count(int(n_taken_env_steps), "agent.n_taken_env_steps")
        )
        self.per_sample = bool(agent_cfg.get("per_sample", False))
        adapt_cfg = agent_cfg.get("adapt")
        self.adaptation = (
            AdaJEPAAdaptation(
                wm=self.wm,
                preprocessor=self.preprocessor,
                frameskip=self.frameskip,
                **dict(adapt_cfg),
            )
            if adapt_cfg
            else None
        )
        self.agent = PlannerAgent(
            self.planner,
            n_taken_fs_actions=n_taken_fs_actions,
            reuse_actions=bool(agent_cfg.get("reuse_actions", True)),
            adaptation=self.adaptation,
        )

        self.tag_color = _TAG_COLOR_ADAPTIVE if self.adaptation is not None else _TAG_COLOR_FROZEN
        """Video badge color: red for the adaptive arm, blue for the frozen one."""

        self.task_spec.save("task_spec.npz")
        log.info("Saved the task spec to task_spec.npz")

        self.episodes: list[BatchEpisode] = []
        """The episodes of the latest ``perform_planning`` call (one per sample
        in the per-sample protocol, a single batched episode otherwise)."""

    def perform_planning(self) -> dict[str, Any]:
        warm_start = self.task_spec.gt_actions if self.debug_dset_init else None
        # per-replan records stream in as each replan finishes (_stream_replan)
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.per_iter_filename)
        # a reused run directory must not keep another run's actions beside
        # this run's task_spec.npz (save_episodes off, or a run that dies early)
        with contextlib.suppress(FileNotFoundError):
            os.remove("episodes.npz")
        if self.per_sample:
            episodes = [self._run_sample(i, warm_start) for i in range(self.n_evals)]
            action_len = np.concatenate([episode.fs_actions_to_success for episode in episodes])
            records = [
                rec
                for i, episode in enumerate(episodes)
                for rec in self._episode_records(episode, sample_idx=i)
            ]
        else:
            episode = self._run_batched(warm_start)
            episodes = [episode]
            action_len = episode.fs_actions_to_success.copy()
            records = self._episode_records(episode, sample_idx=None)
        self.episodes = episodes
        if self.save_episodes:
            save_episodes(episodes)
        if self.adaptation is not None:
            # final artifacts come from the model exactly as it entered planning
            self.adaptation.restore()
        self._write_reports(records, action_len)

        # One source of truth: the episodes' ledgers — sticky verdicts under
        # the configured success_check and the metrics recorded at the reach
        # step, never a re-execution of the actions.
        logs: dict[str, Any] = {
            f"final_eval/{k}": v for k, v in self._final_report(episodes).items()
        }
        # TODO(#31): log once — make the logs.json sink a RunLogger and fan out.
        self.wandb_run.log(logs)
        if self.cfg.get("save_task_success", False):
            # one verdict per task, in task-spec order, for splits of the success rate
            # (e.g. by goal distance) computed from task_spec.npz afterwards
            logs["final_eval/task_success"] = [bool(d) for e in episodes for d in e.done]
        self._dump_logs(logs)
        return logs

    def _final_report(self, episodes: list[BatchEpisode]) -> dict[str, float]:
        """Pool the episodes' summaries with one weight per sample (a batched
        run is one episode of ``n_evals`` rows; a per-sample run is ``n_evals``
        episodes of one row) and write the video / latent artifacts for the
        first ``n_plot_samples`` samples."""
        summaries = [summarize(episode) for episode in episodes]
        weights = np.array([episode.batch_size for episode in episodes], dtype=np.float64)
        keys = [key for key in summaries[0] if all(key in s for s in summaries)]
        logs = {
            key: float(np.sum([s[key] * w for s, w in zip(summaries, weights, strict=True)]))
            / float(weights.sum())
            for key in keys
        }
        # Medians must pool final samples, not average per-episode medians.
        for metric in (
            "heading_error",
            "position_success",
            "strict_position_success",
            "pose_success_30deg",
        ):
            key = f"median_{metric}"
            if key in logs:
                values = np.concatenate(
                    [episode.metrics[metric][:, episode.num_env_steps - 1] for episode in episodes]
                )
                logs[key] = float(np.median(values))
        goal = self.task_spec.goal
        if self.n_plot_samples > 0:
            if not isinstance(goal, ObsGoal):
                log.info("goal is %r: no video/latent artifacts (they need a goal frame)", goal)
            elif self.per_sample:
                for i, episode in enumerate(episodes[: self.n_plot_samples]):
                    obs_g = goal.select(np.array([i])).obs
                    self._save_artifacts(episode, obs_g, f"output_final_s{i}")
            else:
                self._save_artifacts(episodes[0], goal.obs, "output_final")
        return logs

    @property
    def tasks(self) -> Sequence[Any] | np.ndarray:
        """What the env judges each episode against: the goal states, or one
        ``None`` per episode when the env judges by itself."""
        spec = self.task_spec
        return spec.state_g if spec.state_g is not None else [None] * len(spec)

    def _save_artifacts(self, episode: BatchEpisode, obs_g: ObsDict, filename: str) -> None:
        common: dict[str, Any] = dict(
            obs_g=obs_g,
            wm=self.wm,
            preprocessor=self.preprocessor,
            filename=filename,
            n_plot_samples=self.n_plot_samples,
        )
        save_video(episode, tag_color=self.tag_color, decode=self.decode_for_viz, **common)
        if self.save_latents:
            save_latents(episode, **common)

    def _run_batched(self, warm_start: torch.Tensor | None) -> BatchEpisode:
        """One episode over the full vector env. The episode starts from the frame
        this reset emits (not one rendered earlier: under a corruption wrapper
        drawing fresh noise, the two differ)."""
        self.agent.initial_warm_start = warm_start
        obs_0, _ = self.env.reset(self.eval_seed, self.task_spec.state_0, self.task_spec.params)
        return run_episode(
            self.agent,
            self.env,
            _as_frame(obs_0),
            self.task_spec.goal,
            self.action_spec,
            tasks=self.tasks,
            max_replans=self.max_replans,
            keep_env_stride_frames=self.keep_env_stride_frames,
            success_check=self.success_check,
            on_replan=self._stream_replan,
        )

    def _run_sample(self, index: int, warm_start: torch.Tensor | None) -> BatchEpisode:
        """One batch-1 episode over one member env (``sub_env``; independent adaptation:
        the agent's ``reset`` restores pre-adaptation weights per episode)."""
        sub = self.env.sub_env(index)
        env_i = SyncVectorAgentEnv([lambda: sub])
        goal = self.task_spec.goal
        obs_0, _ = env_i.reset(
            [self.eval_seed[index]],
            self.task_spec.state_0[index : index + 1],
            self.task_spec.params[index : index + 1],
        )
        self.planner.logging_suffix = f"_s{index}"
        self.agent.initial_warm_start = (
            warm_start[index : index + 1] if warm_start is not None else None
        )
        try:
            return run_episode(
                self.agent,
                env_i,
                _as_frame(obs_0),
                goal.select(np.array([index])) if goal is not None else None,
                self.action_spec,
                tasks=self.tasks[index : index + 1],
                max_replans=self.max_replans,
                keep_env_stride_frames=self.keep_env_stride_frames,
                success_check=self.success_check,
                on_replan=lambda episode: self._stream_replan(episode, sample_idx=index),
            )
        finally:
            self.planner.logging_suffix = ""

    # TODO(#31): _episode_records and _write_reports read only the episode
    # ledger; they belong in planning/report.py, leaving the session as wiring.
    def _episode_records(
        self, episode: BatchEpisode, sample_idx: int | None
    ) -> list[dict[str, Any]]:
        """One record per executed replan: protocol position, success-so-far,
        and whatever the adaptation logged (batched episodes pool the batch,
        so success becomes a rate)."""
        return [self._replan_record(episode, entry, sample_idx) for entry in episode.logs]

    def _replan_record(
        self, episode: BatchEpisode, entry: dict[str, Any], sample_idx: int | None
    ) -> dict[str, Any]:
        # Success-so-far at a replan never changes later: a later reach counts
        # at a later step, so a streamed record equals the end-of-run one.
        step = entry["replan"]
        reached = episode.fs_actions_to_success <= step * self.agent.n_taken_fs_actions
        rec: dict[str, Any] = {"step": step}
        if sample_idx is None:
            rec["success_rate"] = float(np.mean(reached))
        else:
            rec["sample_idx"] = sample_idx
            rec["success"] = bool(reached[0])
        rec.update({key: value for key, value in entry.items() if key != "replan"})
        return rec

    def _stream_replan(self, episode: BatchEpisode, sample_idx: int | None = None) -> None:
        """Report the replan that just finished: its record to ``per_iter_logs.json``
        and, for a batched run, the success-over-replans point to wandb and
        ``logs.json``. A per-sample run's pooled curve needs every sample, so
        ``_write_reports`` writes it at the end."""
        rec = self._replan_record(episode, episode.logs[-1], sample_idx)
        rec.pop("adajepa/step_losses", None)  # CSV-only, written at the end
        with open(self.per_iter_filename, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if sample_idx is None:
            entry = {"mpc/success_rate": rec["success_rate"], "step": rec["step"]}
            self.wandb_run.log(entry)
            self._dump_logs(entry)

    def _write_reports(self, records: list[dict[str, Any]], action_len: np.ndarray) -> None:
        """What only the finished run can write: adaptation step losses to
        ``adajepa_losses.csv`` and, for a per-sample run, the pooled
        success-over-replans curve to wandb and ``logs.json``. Per-replan records
        and a batched run's curve are already out (``_stream_replan``); legacy
        file formats and key names are preserved."""
        if not records:
            return
        csv_rows = [
            {
                "sample_idx": rec.get("sample_idx", -1),
                "mpc_iter": rec["step"],
                "adajepa_step": s + 1,
                "loss": float(loss),
            }
            for rec in records
            for s, loss in enumerate(rec.get("adajepa/step_losses") or [])
        ]
        if csv_rows:
            with open("adajepa_losses.csv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["sample_idx", "mpc_iter", "adajepa_step", "loss"]
                )
                writer.writeheader()
                writer.writerows(csv_rows)
        if not self.per_sample:
            return
        n_taken = self.agent.n_taken_fs_actions
        for step in range(1, max(rec["step"] for rec in records) + 1):
            entry = {
                "mpc/success_rate": float(np.mean(action_len <= step * n_taken)),
                "step": step,
            }
            self.wandb_run.log(entry)
            self._dump_logs(entry)

    def _dump_logs(self, logs: dict[str, Any]) -> None:
        logs_entry = {
            key: (value.item() if isinstance(value, np.float32 | np.int32 | np.int64) else value)
            for key, value in logs.items()
        }
        with open(self.log_filename, "a") as file:
            file.write(json.dumps(logs_entry) + "\n")

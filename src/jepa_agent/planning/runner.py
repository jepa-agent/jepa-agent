"""Planning-evaluation runner: checkpoint -> env -> PlanningSession.

The shared glue behind per-project ``plan.py`` entry points, which stay thin
hydra mains composing a config and calling :func:`run_planning`.
"""

import logging
from dataclasses import replace

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from jepa_agent._serialization import plain_metadata
from jepa_agent.data.envs.pusht import make_pusht_stats_stub
from jepa_agent.data.transforms import default_transform
from jepa_agent.envs.config import EnvConfig
from jepa_agent.envs.registration import make_env, supports_async
from jepa_agent.envs.vector import SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.envs.vector_async import AsyncVectorAgentEnv
from jepa_agent.logging import init_wandb
from jepa_agent.models.checkpoint import load_jepa_wm
from jepa_agent.planning.session import PlanningSession
from jepa_agent.planning.task_spec import TaskSpec

log = logging.getLogger(__name__)


def build_vector_env(environment: EnvConfig, *, n_evals: int, use_sync: bool) -> VectorAgentEnv:
    """Build a runtime from a reusable semantic config and execution choices."""

    def env_fn():
        return make_env(
            environment.name,
            corruption=environment.corruption,
            corruption_level=environment.corruption_level,
            corruption_seed=environment.corruption_seed,
            **environment.kwargs,
        )

    env_fns = [env_fn for _ in range(n_evals)]
    # The per-sample protocol (agent.per_sample) needs sub_env (member envs); envs
    # without a gymnasium surface (env.sync_only) cannot run in subprocess
    # workers.
    return SyncVectorAgentEnv(env_fns) if use_sync else AsyncVectorAgentEnv(env_fns)


def load_task_environment(cfg: DictConfig) -> tuple[EnvConfig, TaskSpec | None]:
    """Resolve fresh tasks from config, or restore a saved task before env construction."""
    config_path = cfg.get("env_config_path")
    if cfg.task_source == "file":
        if not cfg.get("task_spec_path"):
            raise ValueError("task_source='file' requires task_spec_path")
        if cfg.get("env_kwargs_override"):
            raise ValueError("A saved task cannot accept env_kwargs_override; prepare a new task")
        expected = EnvConfig.load(config_path).resolve() if config_path else None
        task = TaskSpec.load(
            cfg.task_spec_path,
            expected,
            load_trajectories=bool(
                cfg.get("debug_dset_init", False) or cfg.get("save_task_trajectories", False)
            ),
        )
        if cfg.get("corruption") is not None and cfg.corruption != task.environment.corruption:
            raise ValueError(
                "A saved task's sensor config cannot be overridden; prepare a new task"
            )
        if len(task.state_0) != cfg.n_evals:
            raise ValueError(f"Task has {len(task.state_0)} episodes; set n_evals to match")
        log.info("Using the environment and episode seeds saved with %s", cfg.task_spec_path)
        return task.environment, task
    if config_path:
        environment = EnvConfig.load(config_path)
    else:
        config = OmegaConf.to_container(cfg.env, resolve=True)
        assert isinstance(config, dict)
        config.pop("sync_only", None)  # execution policy, not part of the world
        environment = EnvConfig.from_dict(plain_metadata(config))
    if cfg.get("corruption") is not None:
        environment = replace(environment, corruption=cfg.corruption)
    return environment.resolve(), None


def run_planning(cfg: DictConfig) -> dict:
    environment, prepared_task = load_task_environment(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_jepa_wm(cfg.ckpt_path, device=device)
    frameskip = cfg.frameskip or ckpt.meta.get("frameskip")
    if not frameskip:
        raise ValueError("frameskip not in checkpoint meta; pass frameskip=<int> explicitly")
    log.info("Loaded %s (epoch %s), frameskip=%s", cfg.ckpt_path, ckpt.meta.get("epoch"), frameskip)

    from jepa_agent.training import seed_everything

    seed_everything(cfg.seed)
    if cfg.task_source == "segments":
        # Segment targets carry states+actions; no training data needed at eval time.
        dset = make_pusht_stats_stub(default_transform(ckpt.config.image_size))
    else:
        # Non-JEPA checkpoints (e.g. tdmpc2) have no predictor window in their config.
        predictor_cfg = ckpt.config.get("predictor") or {}
        _slicers, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=predictor_cfg.get("num_hist", 1),
            num_pred=predictor_cfg.get("num_pred", 0),
            frameskip=frameskip,
        )
        dset = traj_dsets["valid"]

    use_sync = (
        not supports_async(environment.name)
        or bool(cfg.env.get("sync_only", False))
        or bool(cfg.agent.get("per_sample", False))
    )
    env = build_vector_env(environment, n_evals=cfg.n_evals, use_sync=use_sync)
    try:
        logged_config = OmegaConf.to_container(cfg, resolve=True)
        assert isinstance(logged_config, dict)
        logged_config["env"] = environment.to_dict() | {"sync_only": use_sync}
        logged_config["corruption"] = environment.corruption
        if prepared_task is not None:
            logged_config["task_seeds"] = prepared_task.seeds
        session = PlanningSession(
            cfg,
            wm=model,
            dset=dset,
            env=env,
            environment=environment,
            frameskip=int(frameskip),
            prepared_task=prepared_task,
            wandb_run=init_wandb(
                cfg,
                name=cfg.wandb.get("name"),
                config=logged_config,  # type: ignore[arg-type]
            ),
        )
        return session.perform_planning()
    finally:
        env.close()

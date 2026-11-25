"""Planning-evaluation runner: checkpoint -> env -> PlanningSession.

The shared glue behind per-project ``plan.py`` entry points, which stay thin
hydra mains composing a config and calling :func:`run_planning`.
"""

import logging

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from jepa_agent.data.envs.pusht import make_pusht_stats_stub
from jepa_agent.data.stats import require_stats_source
from jepa_agent.data.transforms import default_transform
from jepa_agent.envs.registration import make_env
from jepa_agent.envs.vector import SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.envs.vector_async import AsyncVectorAgentEnv
from jepa_agent.helpers import seed_everything
from jepa_agent.logging import init_wandb
from jepa_agent.models.checkpoint import load_model
from jepa_agent.planning.session import PlanningSession

log = logging.getLogger(__name__)


def build_vector_env(cfg: DictConfig, use_sync: bool) -> VectorAgentEnv:
    """``n_evals`` member envs from ``env.name`` + ``env.kwargs``, with the
    plan-level ``corruption`` installed as the sensor-level wrapper."""
    kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True) if cfg.env.get("kwargs") else {}
    corruption = cfg.get("corruption")

    if cfg.env.get("vector_cls"):
        if cfg.agent.get("per_sample", False):
            raise ValueError("Native batched environments require agent.per_sample=false")
        vector_cls = hydra.utils.get_class(cfg.env.vector_cls)
        return vector_cls(num_envs=cfg.n_evals, corruption=corruption, **kwargs)  # type: ignore[arg-type]

    def env_fn():
        return make_env(cfg.env.name, corruption=corruption, **kwargs)  # type: ignore[arg-type]

    env_fns = [env_fn for _ in range(cfg.n_evals)]
    # The per-sample protocol (agent.per_sample) needs sub_env (member envs); envs
    # without a gymnasium surface (env.sync_only) cannot run in subprocess
    # workers.
    return SyncVectorAgentEnv(env_fns) if use_sync else AsyncVectorAgentEnv(env_fns)


def fill_planner_discount(planner_cfg: DictConfig, meta: dict) -> None:
    """A planner config with ``discount: null`` (MPPI) plans with the discount the
    checkpoint's value heads were trained under (``meta["discount"]``, recorded by the
    TD-MPC2 trainer), else 0.99; a number in the config overrides. Planners without a
    discount are left alone."""
    if "discount" in planner_cfg and planner_cfg.discount is None:
        planner_cfg.discount = float(meta.get("discount", 0.99))
        log.info("Planner discount from the checkpoint: %s", planner_cfg.discount)


def run_planning(cfg: DictConfig) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(cfg.ckpt_path, device=device)
    frameskip = cfg.frameskip or ckpt.meta.get("frameskip")
    if not frameskip:
        raise ValueError("frameskip not in checkpoint meta; pass frameskip=<int> explicitly")
    log.info("Loaded %s (epoch %s), frameskip=%s", cfg.ckpt_path, ckpt.meta.get("epoch"), frameskip)
    fill_planner_discount(cfg.planner, ckpt.meta)

    seed_everything(cfg.seed)
    if cfg.task_source != "segments":
        require_stats_source(ckpt.norm_stats, cfg.dataset, str(cfg.ckpt_path))
    if cfg.task_source == "segments":
        # Segment targets carry states+actions; no training data needed at eval time.
        if ckpt.norm_stats is None:
            log.warning(
                "%s records no normalization statistics; the segments stub scales with the "
                "DINO-WM PushT constants",
                cfg.ckpt_path,
            )
        dset = make_pusht_stats_stub(default_transform(ckpt.config.image_size), ckpt.norm_stats)
    else:
        # Non-JEPA checkpoints (e.g. tdmpc2) have no predictor window in their config.
        predictor_cfg = ckpt.config.get("predictor") or {}
        _slicers, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=predictor_cfg.get("num_hist", 1),
            num_pred=predictor_cfg.get("num_pred", 0),
            frameskip=frameskip,
            # the checkpoint's statistics scale the planner's actions and proprio
            **({"norm_stats": ckpt.norm_stats} if ckpt.norm_stats is not None else {}),
        )
        dset = traj_dsets["valid"]

    use_sync = bool(cfg.env.get("sync_only", False)) or bool(cfg.agent.get("per_sample", False))
    env = build_vector_env(cfg, use_sync)
    try:
        session = PlanningSession(
            cfg,
            wm=model,
            dset=dset,
            env=env,
            env_name=cfg.env.name,
            frameskip=int(frameskip),
            wandb_run=init_wandb(
                cfg,
                name=cfg.wandb.get("name"),
                config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
            ),
        )
        return session.perform_planning()
    finally:
        env.close()

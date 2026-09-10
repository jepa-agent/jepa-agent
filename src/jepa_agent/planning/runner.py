"""Planning-evaluation runner: checkpoint -> env under shift -> PlanningSession.

The shared glue behind per-project ``plan.py`` entry points, which stay thin
hydra mains composing a config and calling :func:`run_planning`.
"""

import logging
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from jepa_agent.data.envs.pusht import make_pusht_stats_stub
from jepa_agent.data.transforms import default_transform
from jepa_agent.envs.registration import make_env
from jepa_agent.envs.shifts import (
    DynamicsShift,
    LayoutShift,
    ShapeShift,
    ShiftSpec,
    VisualShift,
)
from jepa_agent.envs.vector import AsyncVectorAgentEnv, SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.models.checkpoint import load_jepa_wm
from jepa_agent.planning.session import PlanningSession

log = logging.getLogger(__name__)

_AXIS_TYPES = {
    "shape": ShapeShift,
    "visual": VisualShift,
    "dynamics": DynamicsShift,
    "layout": LayoutShift,
}


def build_shift(shift_cfg: Any) -> ShiftSpec | None:
    """Config mapping -> ShiftSpec; axes left null are unshifted."""
    if not shift_cfg:
        return None
    axes = {
        name: cls(**shift_cfg[name]) for name, cls in _AXIS_TYPES.items() if shift_cfg.get(name)
    }
    return ShiftSpec(**axes) if axes else None


def build_vector_env(cfg: DictConfig, use_sync: bool) -> VectorAgentEnv:
    shift = build_shift(cfg.get("shift"))
    kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True) if cfg.env.get("kwargs") else {}

    def env_fn():
        return make_env(cfg.env.name, shift=shift, **kwargs)  # type: ignore[arg-type]

    env_fns = [env_fn for _ in range(cfg.n_evals)]
    # The per-sample protocol (agent.per_sample) needs sub_env views; envs
    # without a gymnasium surface (env.sync_only) cannot run in subprocess
    # workers.
    return SyncVectorAgentEnv(env_fns) if use_sync else AsyncVectorAgentEnv(env_fns)


def run_planning(cfg: DictConfig) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_jepa_wm(cfg.ckpt_path, device=device)
    frameskip = cfg.frameskip or ckpt.meta.get("frameskip")
    if not frameskip:
        raise ValueError("frameskip not in checkpoint meta; pass frameskip=<int> explicitly")
    log.info("Loaded %s (epoch %s), frameskip=%s", cfg.ckpt_path, ckpt.meta.get("epoch"), frameskip)

    from jepa_agent.training import seed_everything

    seed_everything(cfg.seed)
    if cfg.goal_source == "segments":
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

    # deferred: jepa_agent.training's package import pulls the accelerate stack
    from jepa_agent.training import init_wandb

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

"""Planning-evaluation entry point: checkpoint -> env under shift -> PlanningSession.

Frozen arm:   python projects/adajepa/plan.py ckpt_path=/path/model_final.pt
AdaJEPA arm:  python projects/adajepa/plan.py --config-name=adajepa \\
                  ckpt_path=... segments_path=...
Shifted eval: ... 'shift.visual={corruption: blur}' or 'shift.shape={shape: L}'
"""

import logging

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from jepa_agent.checkpoint import load_world_model
from jepa_agent.data.transforms import default_transform
from jepa_agent.envs.registration import make_env
from jepa_agent.envs.shifts import ShapeShift, ShiftSpec, VisualShift
from jepa_agent.envs.vector import AsyncVectorAgentEnv, SyncVectorAgentEnv, VectorAgentEnv
from jepa_agent.planning import PlanningSession, make_pusht_stats_stub
from jepa_agent.training import init_wandb
from jepa_agent.utils.seeding import seed_everything

log = logging.getLogger(__name__)


def build_shift(shift_cfg) -> ShiftSpec | None:
    """Config mapping -> ShiftSpec (only the axes PushT/PushObj support)."""
    if not shift_cfg:
        return None
    shape = ShapeShift(**shift_cfg.shape) if shift_cfg.get("shape") else None
    visual = VisualShift(**shift_cfg.visual) if shift_cfg.get("visual") else None
    if shape is None and visual is None:
        return None
    return ShiftSpec(shape=shape, visual=visual)


def build_vector_env(cfg: DictConfig, use_sync: bool) -> VectorAgentEnv:
    shift = build_shift(cfg.get("shift"))
    kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True) if cfg.env.kwargs else {}

    def env_fn():
        return make_env(cfg.env.name, shift=shift, **kwargs)

    env_fns = [env_fn for _ in range(cfg.n_evals)]
    # Per-sample planners (AdaJEPA) need sub_env views -> in-process vectorization;
    # batched planners roll out all episodes concurrently in subprocesses.
    return SyncVectorAgentEnv(env_fns) if use_sync else AsyncVectorAgentEnv(env_fns)


def run_planning(cfg: DictConfig) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_world_model(cfg.ckpt_path, device=device)
    frameskip = cfg.frameskip or ckpt.meta.get("frameskip")
    if not frameskip:
        raise ValueError("frameskip not in checkpoint meta; pass frameskip=<int> explicitly")
    log.info("Loaded %s (epoch %s), frameskip=%s", cfg.ckpt_path, ckpt.meta.get("epoch"), frameskip)

    seed_everything(cfg.seed)
    if cfg.goal_source == "segments":
        # Segment targets carry states+actions; no training data needed at eval time.
        dset = make_pusht_stats_stub(default_transform(ckpt.config.image_size))
    else:
        _slicers, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=ckpt.config.num_hist,
            num_pred=ckpt.config.num_pred,
            frameskip=frameskip,
        )
        dset = traj_dsets["valid"]

    # Per-sample planners need sub_env views; some envs have no gymnasium
    # surface for subprocess workers (env.sync_only).
    use_sync = bool(cfg.env.get("sync_only", False)) or "adajepa" in cfg.planner._target_
    env = build_vector_env(cfg, use_sync)
    try:
        session = PlanningSession(
            cfg,
            wm=model,
            dset=dset,
            env=env,
            env_name=cfg.env.name,
            frameskip=int(frameskip),
            wandb_run=init_wandb(cfg, config=OmegaConf.to_container(cfg, resolve=True)),  # type: ignore[arg-type]
        )
        return session.perform_planning()
    finally:
        env.close()


@hydra.main(config_path="configs", config_name="plan", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

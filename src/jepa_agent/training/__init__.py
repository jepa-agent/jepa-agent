"""Training: trainer orchestration, optimizers, evals, metrics, visualization."""

from jepa_agent.training.evals import err_eval, err_eval_single, openloop_rollout
from jepa_agent.training.metrics_log import MetricAccumulator, init_wandb
from jepa_agent.training.optimizers import OPTIMIZER_KEYS, build_optimizers
from jepa_agent.training.trainer import Trainer
from jepa_agent.training.viz import plot_imgs, plot_samples

__all__ = [
    "OPTIMIZER_KEYS",
    "MetricAccumulator",
    "Trainer",
    "build_optimizers",
    "err_eval",
    "err_eval_single",
    "init_wandb",
    "openloop_rollout",
    "plot_imgs",
    "plot_samples",
]

"""Training: the world-model trainer and its evaluation/logging utilities."""

from jepa_agent.training.trainer import Trainer, init_wandb, seed_everything

__all__ = ["Trainer", "init_wandb", "seed_everything"]

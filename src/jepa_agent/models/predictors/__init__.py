"""Latent-dynamics predictors."""

from jepa_agent.models.predictors.adaln import AdaLNPredictor
from jepa_agent.models.predictors.mlp import MLPPredictor
from jepa_agent.models.predictors.vit import ViTPredictor

__all__ = ["AdaLNPredictor", "MLPPredictor", "ViTPredictor"]

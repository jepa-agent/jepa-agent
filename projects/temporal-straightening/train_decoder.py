"""Decoder-probe entry point for the temporal-straightening world models.

Fits a VQ-VAE pixel decoder head on a trained checkpoint's frozen latents
through the shared probe (``jepa_agent.training.train_decoder``) and writes a
checkpoint that plans identically but can decode rollouts (``decode_for_viz=true``
in plan.py, the open-loop image metrics). Replaces resuming a copied checkpoint
with the encoder and predictor frozen.

Run: python projects/temporal-straightening/train_decoder.py \\
         ckpt_path=<run>/checkpoints/model_latest.pt env=<name> dataset=<name>
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training.train_decoder import run_training


@hydra.main(config_path="configs", config_name="train_decoder", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()

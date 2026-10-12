"""Decoder-probe entry point for TD-MPC2 checkpoints.

Fits a pixel decoder head on a trained checkpoint's frozen latents through the
shared probe (``jepa_agent.training.train_decoder``; a single-token
``transposed_conv`` head here) and writes a checkpoint that plans identically
but can decode imagined rollouts (``decode_for_viz=true`` in plan.py).

Run: python projects/tdmpc2/train_decoder.py ckpt_path=/path/model_100.pt env=<name> dataset=<name>
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training.train_decoder import run_training


@hydra.main(config_path="configs", config_name="train_decoder", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()

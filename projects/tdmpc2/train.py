"""TD-MPC2 training entry point (offline, goal-conditioned).

Run:              python projects/tdmpc2/train.py
Swap components:  tdmpc2/encoder@model.encoder=<name>
                  tdmpc2/predictor@model.predictor=<name>
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training.train_tdmpc2 import run_training


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()

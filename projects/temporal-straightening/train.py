"""Temporal-straightening world-model training entry point.

Baseline (no straightening):  python projects/temporal-straightening/train.py
Straightened (paper method):  python projects/temporal-straightening/train.py \\
                                  --config-name=straighten
Env swap:                     ... env=point_maze dataset=point_maze
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training import Trainer


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

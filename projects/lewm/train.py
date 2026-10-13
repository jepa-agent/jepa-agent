"""LeWM training entry point.

PushT:     python projects/lewm/train.py
Env swap:  ... env=tworoom dataset=tworoom
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training import Trainer


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

"""AdaJEPA world-model training entry point.

Single GPU:      python projects/adajepa/train.py
Multi-GPU:       accelerate launch projects/adajepa/train.py
Common overrides: model/encoder=resnet_spatial model/target=online
                  'model/regularizer@model.regularizers.vicreg=vicreg'
"""

import hydra
from omegaconf import DictConfig

from jepa_agent.training import Trainer


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

"""Egocentric PointMaze train entry point."""

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from jepa_agent.training import Trainer


@hydra.main(config_path="configs", config_name="pointmaze_umaze_ego", version_base="1.3")
def main(cfg: DictConfig) -> None:
    Path("resolved_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

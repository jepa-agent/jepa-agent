"""Planning-evaluation entry point for TD-MPC2 checkpoints (MPPI).

Run: python projects/tdmpc2/plan.py ckpt_path=/path/model_latest.pt
"""

import logging

import hydra
from omegaconf import DictConfig

from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="plan", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

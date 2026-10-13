"""Planning evaluation for LeWM checkpoints.

Our protocols:  python projects/lewm/plan.py --config-name=plan_gd|plan_cem|plan_mpc ckpt_path=...
Their CEM:      ... --config-name=plan_lewm_cem
"""

import logging

import hydra
from omegaconf import DictConfig

from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="plan_lewm_cem", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

"""Planning evaluation for temporal-straightening checkpoints.

Open-loop GD:  python projects/temporal-straightening/plan.py --config-name=plan_gd \\
                   ckpt_path=... env=point_maze dataset=point_maze
Open-loop CEM: ... --config-name=plan_cem
MPC + GD:      ... --config-name=plan_mpc
"""

import logging

import hydra
from omegaconf import DictConfig

from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="plan_gd", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

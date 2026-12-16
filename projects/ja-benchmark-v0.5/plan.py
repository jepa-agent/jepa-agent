"""Benchmark v0.5 planning entry point: closed-loop MPC with a GD or CEM sub-planner.

    python projects/ja-benchmark-v0.5/plan.py --config-name=plan_mpc planner=gd seed=42 \
        env=point_maze dataset=point_maze ckpt_path=<run>/checkpoints/model_latest.pt \
        hydra.run.dir=<run>/plan/latest/mpc_gd/seed42
"""

import logging

import hydra
from omegaconf import DictConfig

from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="plan_mpc", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

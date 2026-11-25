"""SVReg planning-evaluation entry point: checkpoint -> env -> CEM MPC.

python projects/svreg/plan.py --config-name=paper/plan_pusht seed=100 \\
    ckpt_path=<run>/checkpoints/model_latest.pt
Tasks: --config-name=paper/plan_pusht | paper/plan_umaze | paper/plan_medium
First person: --config-name=paper/plan_ego_<umaze|medium>_<easy|hard>
Cube: --config-name=paper/plan_cube (then svreg_cube.py <run dirs> for the >=4 cm split)
Shared recipe PushT (unbounded actions): --config-name=shared_recipe/plan_pusht
"""

import logging

import hydra
import svreg_cube  # noqa: F401  (the Cube paper configs' hydra targets)
from omegaconf import DictConfig

from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="paper/plan_pusht", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()

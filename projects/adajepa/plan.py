"""Planning-evaluation entry point: checkpoint -> env under shift -> PlanningSession.

Frozen arm:   python projects/adajepa/plan.py ckpt_path=/path/model_final.pt
AdaJEPA arm:  python projects/adajepa/plan.py --config-name=adajepa \\
                  ckpt_path=... segments_path=...
Shifted eval: ... 'shift.visual={corruption: blur}' or 'shift.shape={shape: L}'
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

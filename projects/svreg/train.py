"""SVReg world-model training entry point.

Paper setting:  python projects/svreg/train.py --config-name=paper/pusht/slow_svreg training.seed=0
                --config-name=paper/<pusht|umaze|medium>/<svreg|slow_svreg|vicreg>
First person:   --config-name=paper/ego_<umaze|medium>/<svreg|slow_svreg>_<easy|hard>
Cosine (ego):   --config-name=cosine/ego_<umaze|medium>/slow_svreg_hard
Shared recipe:  --config-name=shared_recipe/<task>/<sigreg|vicreg|svreg|slow_svreg|slow_svreg_id>
Cube:           --config-name=paper/cube/<svreg|slow_svreg>
"""

import hydra
import svreg_cube  # noqa: F401  (the Cube paper configs' hydra targets)
from omegaconf import DictConfig

from jepa_agent.training import Trainer


@hydra.main(config_path="configs", config_name="paper/pusht/slow_svreg", version_base="1.3")
def main(cfg: DictConfig) -> None:
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

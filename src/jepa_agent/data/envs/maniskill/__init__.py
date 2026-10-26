"""ManiSkill data: loading and converting ManiSkill3 collections.

- :mod:`.mmbench2`: the loader for converted collections, bound to the task table.
- :mod:`.convert`: raw mmbench2 collections to the collection layout.
"""

from jepa_agent.data.envs.maniskill.mmbench2 import ManiSkillDataset, load_maniskill_slice_train_val

__all__ = ["ManiSkillDataset", "load_maniskill_slice_train_val"]

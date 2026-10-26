"""ManiSkill data: loading, converting and collecting ManiSkill3 collections.

- :mod:`.mmbench2`: the loader for converted collections, bound to the task table.
- :mod:`.convert`: raw mmbench2 collections to the collection layout.
- :mod:`.ppo`: state-based PPO actors, and ManiSkill3's baseline checkpoints.
- :mod:`.collect`: collect episodes from PPO policies, with action noise and transforms.
- :mod:`.render`: render a further camera view of a collection by replaying its states.
"""

from jepa_agent.data.envs.maniskill.mmbench2 import ManiSkillDataset, load_maniskill_slice_train_val

__all__ = ["ManiSkillDataset", "load_maniskill_slice_train_val"]

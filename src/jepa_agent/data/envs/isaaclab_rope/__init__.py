"""Isaac Lab rope data: loading and collecting rope collections.

- :mod:`.loader`: the collection loader at the registered env's widths.
- :mod:`.collect`: collect trajectories from the registered env into train/val splits.
"""

from jepa_agent.data.envs.isaaclab_rope.loader import load_isaaclab_rope_slice_train_val

__all__ = ["load_isaaclab_rope_slice_train_val"]

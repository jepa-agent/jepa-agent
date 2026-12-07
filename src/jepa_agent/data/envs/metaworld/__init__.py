"""Meta-World data: loading and collecting scripted-policy collections.

- :mod:`.loader`: the shared collection loader at the stored widths.
- :mod:`.collect`: collect scripted-policy episodes into a LeRobot v3.0 collection.
"""

from jepa_agent.data.envs.metaworld.loader import load_metaworld_slice_train_val

__all__ = ["load_metaworld_slice_train_val"]

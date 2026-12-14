"""Per-environment dataset loaders, one module (or package) per env suite.

Each builds on the format-agnostic ``TrajDataset``/``TrajSlicerDataset`` from
:mod:`jepa_agent.data.traj_dataset`. A suite with only a loader is one module
(``point_maze.py``). A suite that also collects or converts its data is a
package: the loader module beside ``collect.py`` / ``convert.py``, each run as
``python -m jepa_agent.data.envs.<suite>.<step>``, with an ``__init__`` that
re-exports the loader so dataset ``_target_``s name the package. A new suite
adds its loader here plus a ``configs/dataset/`` entry.
"""

"""Per-environment dataset loaders, one module (or package) per env suite.

Each builds on the format-agnostic ``TrajDataset``/``TrajSlicerDataset`` from
:mod:`jepa_agent.data.traj_dataset`; future suites (ogbench, metaworld, ...)
add a module here plus a ``configs/dataset/`` entry.
"""

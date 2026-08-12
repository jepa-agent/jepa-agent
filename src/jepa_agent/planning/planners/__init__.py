"""The planner zoo.

Flat planners optimize a full action sequence in latent space (`gd`, `cem`);
`mpc` replans with a sub-planner and executes prefixes in the env. New
planners: subclass ``BasePlanner`` and add ``configs/planner/<name>.yaml``.
Import from the submodules directly.
"""

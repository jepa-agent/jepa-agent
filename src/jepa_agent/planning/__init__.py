"""Planning: goal-conditioned control by optimizing action sequences.

Layout: ``planners/`` (the planner zoo), ``adajepa/`` (test-time adaptation
on top of MPC), ``objectives.py`` (what to optimize),
``tasks.py`` (sampling the eval task set), ``evaluator.py`` (replay-based
scoring in the env), ``session.py`` (assembles one planning evaluation), and
``runner.py`` (entry-point glue: checkpoint -> env under shift -> session).
Import from the submodules directly.
"""

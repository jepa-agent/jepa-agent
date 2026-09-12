"""Planning: goal-conditioned control by optimizing action sequences.

Layout: ``planners/`` (the planner zoo, flat optimizers), ``objectives.py``
(what to optimize), ``task_spec.py`` (portable task values),
``tasks.py`` (preparing tasks from datasets or recordings),
``report.py`` (summaries and artifacts from the finished episode), ``session.py`` (assembles one
planning evaluation and drives the agent loop), and ``runner.py``
(entry-point glue: checkpoint -> env -> session).
Import from the submodules directly.
"""

"""Agents: acting entities, as verbs, driven through explicit episodes.

``run_episode(agent, executor, obs_0, goal, max_replans=..., max_env_steps=...)``
(either budget, or both as a consistency check) alternates the
agent's verbs (``reset``/``act``/``adapt``/``should_stop``) with the
executor's ``execute``, holding the loop state in a ``BatchEpisode``. Agents
learn through a composable ``Adaptation`` strategy behind the ``adapt`` verb;
executors hold all privileged env state. Design: docs/design/agents.md.

This package currently defines the interfaces and the planner-backed agent;
executors and the migration of the MPC planners onto agents land separately.
Import from the submodules directly.
"""

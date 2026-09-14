"""Agents: acting entities, as verbs, driven through explicit episodes.

``run_episode(agent, env, obs_0, goal, action_spec, max_replans=..., max_env_steps=...)``
(either budget, or both as a consistency check) alternates the agent's verbs
(``reset``/``act``/``adapt``/``should_stop``) with the goal-conditioned env's
``step``, holding the loop state in a ``BatchEpisode``. Agents learn through
a composable ``Adaptation`` strategy behind the ``adapt`` verb; the env holds
all privileged state. Design: docs/design/agents.md.

This package currently defines the interfaces and the planner-backed agent;
the migration of the MPC planners onto agents lands separately. Import from
the submodules directly.
"""

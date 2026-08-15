"""Agents: acting entities that own the episode loop.

``BaseAgent.rollout`` sequences observe -> act -> execute -> adapt; agents
vary through the verbs (``reset``/``act``/``adapt``), execute through an
``Executor`` (which holds all privileged env state), and learn through a
composable ``Adaptation`` strategy. Design: docs/design/agents.md.

This package currently defines the interfaces and the planner-backed agent;
executors and the migration of the MPC planners onto agents land separately.
Import from the submodules directly.
"""

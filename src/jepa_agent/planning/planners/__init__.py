"""The planner zoo: flat optimizers over one plan.

Flat planners optimize a full action sequence in latent space (`gd`, `cem`)
behind the ``PlannerLike`` seam; closed-loop control is the agent loop
(``jepa_agent.agents``), not a planner class. New planners: subclass
``BasePlanner`` and add ``configs/planner/<name>.yaml``. Import from the
submodules directly.
"""

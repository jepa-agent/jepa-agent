"""Model-free RL baselines — the number a world model plus a planner has to beat.

Deliberately small: :mod:`~jepa_agent.agents.rl_agents.rope_task` turns the
batched rope env into RL currency (a fixed-horizon goal-reaching MDP with a dense
reward), and :mod:`~jepa_agent.agents.rl_agents.ppo` is PPO over it. Nothing here
is imported by the agent/planner stack — an RL baseline is trained and scored on
its own, then compared through the env's own criterion.

Why PPO, and why written out rather than pulled in: the rope env is batched *in
the simulator* (N worlds in one Newton model), which is already the shape PPO
wants, so a third-party trainer would need a gymnasium adapter costing about as
much code as the algorithm. PPO has no replay buffer, no target networks and no
entropy auto-tuning to get subtly wrong, and it parallelises almost perfectly
across envs — which is exactly the axis batching made cheap.

An important caveat on what this baseline is: it acts on the **privileged rope
state**, not on the 224x224 frames the world-model agent sees. That makes it an
oracle-state upper bound, not a like-for-like comparison. Pixel RL is a different
(and much larger) sample budget.
"""

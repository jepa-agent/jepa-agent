"""Manipulation environments on the NVIDIA Newton physics engine.

One engine package, one task per subpackage. :mod:`~jepa_agent.envs.newton.scene`
owns the Franka, the solvers, the IK, the cameras and the push primitive; a task
subclasses :class:`~jepa_agent.envs.newton.scene.NewtonScene` and adds only the
object being manipulated (:mod:`~jepa_agent.envs.newton.rope`).

Requires the ``envs-rope`` extra and a CUDA device. Nothing is re-exported here:
the simulator modules import Newton at module scope, and the task packages'
pure surfaces must stay importable without it.
"""

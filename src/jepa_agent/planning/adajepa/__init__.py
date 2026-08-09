"""AdaJEPA: test-time adaptation of the world model during MPC planning."""

from jepa_agent.planning.adajepa.mpc import AdaJEPAMPCPlanner
from jepa_agent.planning.adajepa.tta import AdaJEPATrainer

__all__ = ["AdaJEPAMPCPlanner", "AdaJEPATrainer"]

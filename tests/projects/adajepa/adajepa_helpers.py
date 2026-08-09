"""Instrumented sub-planner for AdaJEPA behavioral tests: records the model's
train/eval mode and the adapted parameter values at every replan."""

from planning_helpers import ScriptedSubPlanner


class RecordingScriptedPlanner(ScriptedSubPlanner):
    """Snapshots model state at each `plan` call, before delegating."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: list[dict] = []

    def plan(self, obs_0, obs_g, actions=None, step=None):
        self.records.append(
            {
                "step": step,
                "warm_start": actions is not None,
                "model_training": self.wm.training,
                "predictor_training": self.wm.predictor.training,
                "encoder_training": self.wm.encoder.training,
                "adapted_params": [
                    p.detach().clone() for p in self.wm.predictor.tta_parameters(True)
                ],
            }
        )
        return super().plan(obs_0, obs_g, actions=actions, step=step)

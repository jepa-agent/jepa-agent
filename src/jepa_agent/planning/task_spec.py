"""Portable task values: environment context and selected trajectory endpoints."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jepa_agent._serialization import file_digest, numeric_array, plain_metadata
from jepa_agent.data.trajectory import Trajectory
from jepa_agent.envs.config import EnvConfig
from jepa_agent.goals import Goal, ObsGoal, TextGoal
from jepa_agent.modalities import Modality

_OBS_G_PREFIX = "obs_g."


@dataclass(kw_only=True)
class TaskSpec:
    """A batch of endpoint tasks under one shared environment definition.

    States are privileged reset/evaluation inputs. Goal observations are kept
    because reset need not reproduce a mid-trajectory frame (PushT advances
    physics on reset, and sensor corruption can be stochastic). The execution
    episode obtains its start observation from its own reset.
    """

    environment: EnvConfig
    state_0: np.ndarray
    state_g: np.ndarray
    params: list[dict[str, Any]]
    goal: Goal
    goal_H: int
    seeds: list[int]
    demonstrations: list[Trajectory] | None = None
    """Optional connecting trajectories in environment units, outside the task payload."""

    def __post_init__(self) -> None:
        self.state_0 = numeric_array(self.state_0, name="state_0")
        self.state_g = numeric_array(self.state_g, name="state_g")
        if self.state_0.ndim != 2 or self.state_g.shape != self.state_0.shape:
            raise ValueError("Task start and goal states must have matching (B, S) shapes")
        batch = len(self.state_0)
        if batch == 0 or len(self.params) != batch or len(self.seeds) != batch:
            raise ValueError("Tasks need one params mapping and seed per nonempty batch row")
        if self.goal_H <= 0:
            raise ValueError("Task goal_H must be positive")
        self.params = plain_metadata(self.params)
        self.seeds = plain_metadata(self.seeds)
        if isinstance(self.goal, ObsGoal) and any(
            len(value) != batch for value in self.goal.obs.values()
        ):
            raise ValueError("Goal observations must match the task batch size")
        if self.demonstrations is not None and (
            len(self.demonstrations) != batch
            or any(len(traj.actions) != self.goal_H for traj in self.demonstrations)
        ):
            raise ValueError("Demonstrations must have B trajectories of goal_H actions")

    @property
    def env_name(self) -> str:
        return self.environment.name

    @property
    def reference_actions(self) -> np.ndarray | None:
        """Connecting actions in env units; model conversion belongs to the session."""
        if self.demonstrations is None:
            return None
        return np.stack([traj.actions for traj in self.demonstrations])

    @classmethod
    def from_trajectories(
        cls,
        *,
        environment: EnvConfig,
        trajectories: Sequence[Trajectory],
        seeds: Sequence[int],
        starts: Sequence[int] | None = None,
        goals: Sequence[int] | None = None,
    ) -> "TaskSpec":
        """Select endpoint frames without constructing or replaying an environment.

        One trajectory can supply many tasks. Selected intervals must share a
        horizon for batched evaluation; states are required only here, not by
        the trajectory data format.
        """
        starts = [0] * len(trajectories) if starts is None else starts
        goals = [len(traj.actions) for traj in trajectories] if goals is None else goals
        selected = [
            traj.select(start, goal)
            for traj, start, goal in zip(trajectories, starts, goals, strict=True)
        ]
        if not selected:
            raise ValueError("Goal-state tasks require nonempty trajectories with states")
        states = []
        for trajectory in selected:
            if trajectory.states is None:
                raise ValueError("Goal-state tasks require trajectories with states")
            if trajectory.observations.keys() != selected[0].observations.keys():
                raise ValueError("Task trajectories must have the same observation channels")
            states.append(trajectory.states)
        return cls(
            environment=environment,
            state_0=np.stack([state[0] for state in states]),
            state_g=np.stack([state[-1] for state in states]),
            params=[traj.params for traj in selected],
            goal=ObsGoal(
                obs={
                    key: np.stack([traj.observations[key][-1:] for traj in selected])
                    for key in selected[0].observations
                }
            ),
            goal_H=len(selected[0].actions),
            seeds=list(seeds),
            demonstrations=selected,
        )

    def save(self, path: str | Path, *, save_trajectories: bool = False) -> None:
        """Save endpoints and a reference to a shared environment YAML.

        ``save_trajectories`` also exports demonstrations as independent NPZs,
        referenced by path and content hash. Otherwise only the task NPZ and
        environment YAML are needed; no dataset or intermediate actions.
        """
        arrays: dict[str, Any] = {"state_0": self.state_0, "state_g": self.state_g}
        if isinstance(self.goal, ObsGoal):
            goal_meta = {"type": "obs"}
            arrays |= {_OBS_G_PREFIX + key.value: value for key, value in self.goal.obs.items()}
        elif isinstance(self.goal, TextGoal):
            goal_meta = {"type": "text", "text": self.goal.text}
        else:
            raise TypeError(f"Cannot serialize goal format {type(self.goal).__name__}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        env_path = path.parent / f"env-{self.environment.digest}.yaml"
        self.environment.save(env_path)
        meta: dict[str, Any] = {
            "version": 3,
            "goal": goal_meta,
            "environment": {"path": env_path.name, "sha256": self.environment.digest},
            "goal_H": self.goal_H,
            "params": self.params,
            "seeds": self.seeds,
        }
        if save_trajectories and self.demonstrations is not None:
            directory = path.parent / f"{path.stem}.trajectories"
            directory.mkdir(exist_ok=True)
            references = []
            for index, traj in enumerate(self.demonstrations):
                traj_path = directory / f"{index:06d}.npz"
                traj.save(traj_path)
                references.append(
                    {
                        "path": str(traj_path.relative_to(path.parent)),
                        "sha256": file_digest(traj_path),
                    }
                )
            meta["demonstrations"] = references
        np.savez(path, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(
        cls,
        path: str | Path,
        environment: EnvConfig | None = None,
        *,
        load_trajectories: bool = False,
    ) -> "TaskSpec":
        """Load the saved environment; optionally assert an exact config match.

        No simulator imports are required. Old specs missing semantic context
        must be regenerated; guessing their environment would change the task.
        """
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("version") not in (2, 3):
                raise ValueError("Task spec lacks a versioned environment config; regenerate it")
            goal_meta = {"type": "obs"} if meta["version"] == 2 else meta["goal"]
            goal: Goal
            if goal_meta["type"] == "obs":
                goal = ObsGoal(
                    obs={
                        Modality(key.removeprefix(_OBS_G_PREFIX)): data[key]
                        for key in data.files
                        if key.startswith(_OBS_G_PREFIX)
                    }
                )
            elif goal_meta["type"] == "text":
                goal = TextGoal(text=goal_meta["text"])
            else:
                raise ValueError(f"Unknown saved goal format {goal_meta['type']!r}")
            reference = meta["environment"]
            saved_env = EnvConfig.load(path.parent / reference["path"])
            if saved_env.digest != reference["sha256"]:
                raise ValueError("The task's environment config has changed since it was saved")
            if environment is not None and saved_env != environment:
                raise ValueError(
                    f"Task environment config mismatch: saved '{saved_env.name}', "
                    f"requested '{environment.name}'; constructor and sensor settings must match"
                )
            demonstrations = None
            if load_trajectories and "demonstrations" in meta:
                demonstrations = []
                for ref in meta["demonstrations"]:
                    traj_path = path.parent / ref["path"]
                    if file_digest(traj_path) != ref["sha256"]:
                        raise ValueError(f"Demonstration has changed: {traj_path}")
                    demonstrations.append(Trajectory.load(traj_path))
            return cls(
                environment=saved_env,
                state_0=data["state_0"],
                state_g=data["state_g"],
                params=meta["params"],
                seeds=meta["seeds"],
                goal=goal,
                goal_H=int(meta["goal_H"]),
                demonstrations=demonstrations,
            )

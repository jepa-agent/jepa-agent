"""Prepare reset inputs and goals; save reusable evaluation configuration."""

import pickle
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from jepa_agent._serialization import file_digest, numeric_array, plain_metadata
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.traj_dataset import TrajDataset
from jepa_agent.data.trajectory import Trajectory
from jepa_agent.envs.config import EnvConfig
from jepa_agent.envs.vector import VectorAgentEnv
from jepa_agent.goals import Goal, ObsGoal, TextGoal
from jepa_agent.modalities import Modality


@dataclass
class TaskContext:
    """Task preparation inputs; runtime configuration is not part of saved data."""

    dset: TrajDataset | None
    env: VectorAgentEnv
    environment: EnvConfig
    preprocessor: Preprocessor
    eval_seed: list[int]
    n_evals: int
    goal_H: int
    seed: int
    evaluation_path: str | None = None
    segments_path: str | None = None
    env_kwargs_override: Mapping[str, Any] = field(default_factory=dict)
    trajectory_paths: Sequence[str] = ()
    trajectory_start: int = 0
    load_trajectories: bool = False

    def episode_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Defaults < recorded episode context < explicit evaluation overrides.

        Constructor defaults remain in ``environment``; reset and sampling
        receive the same copied, plain per-episode mapping. Explicit nulls are
        retained, and unsupported knobs are rejected by the environment.
        """
        return plain_metadata(dict(params) | dict(self.env_kwargs_override))


def _sample_traj_segment_from_dset(
    ctx: TaskContext, traj_len: int
) -> tuple[list[np.ndarray], list[torch.Tensor], list[dict]]:
    """Sample segments via the legacy global RNG, normalizing params once."""
    if ctx.dset is None:
        raise ValueError("This source requires a trajectory dataset")
    states, actions, params = [], [], []
    if not any(ctx.dset.get_seq_length(i) >= traj_len for i in range(len(ctx.dset))):
        raise ValueError("No trajectory in the dataset is long enough.")
    for _ in range(ctx.n_evals):
        max_offset = -1
        while max_offset < 0:
            traj_id = random.randint(0, len(ctx.dset) - 1)
            obs, act, state, traj_params = ctx.dset[traj_id]
            max_offset = obs["visual"].shape[0] - traj_len
        offset = random.randint(0, max_offset)
        states.append(state.detach().cpu().numpy()[offset : offset + traj_len])
        actions.append(act[offset : offset + ctx.goal_H])
        params.append(ctx.episode_params(traj_params))
    return states, actions, params


def _replay(
    ctx: TaskContext, init_states: np.ndarray, actions: np.ndarray, params: list[dict]
) -> dict[str, Any]:
    """Record a replay, keeping its reset input distinct from the emitted state."""
    obs_0, states_0 = ctx.env.reset(ctx.eval_seed, init_states, params)
    observations, states = ctx.env.step(actions)
    trajectories = [
        Trajectory(
            observations={
                key: np.concatenate([obs_0[key][index, None], value[index]])
                for key, value in observations.items()
            },
            states=np.concatenate([states_0[index, None], states[index]]),
            actions=actions[index],
            params=params[index],
        )
        for index in range(ctx.n_evals)
    ]
    inputs = trajectory_goals(trajectories)
    # PushT ticks physics during reset, so retain the original reset input.
    inputs["state_0"] = init_states
    return inputs


def _replay_from_dset(ctx: TaskContext, randomize_actions: bool) -> dict[str, Any]:
    states, actions, params = _sample_traj_segment_from_dset(ctx, traj_len=ctx.goal_H + 1)
    stacked_actions = torch.stack(actions)
    if randomize_actions:
        stacked_actions = torch.randn_like(stacked_actions)
    exec_actions = ctx.preprocessor.denormalize_actions(stacked_actions).cpu().numpy()
    return _replay(ctx, np.stack([state[0] for state in states]), exec_actions, params)


def from_dset(ctx: TaskContext) -> dict[str, Any]:
    return _replay_from_dset(ctx, randomize_actions=False)


def from_random_action(ctx: TaskContext) -> dict[str, Any]:
    return _replay_from_dset(ctx, randomize_actions=True)


def from_random_state(ctx: TaskContext) -> dict[str, Any]:
    """Sample under the episode's resolved layout, independent of prior resets."""
    _states, _actions, params = _sample_traj_segment_from_dset(ctx, traj_len=2)
    state_0 = ctx.env.sample_random_start_state(ctx.eval_seed, params)
    state_g = ctx.env.sample_random_goal_state(ctx.eval_seed, state_0, params)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)
    return dict(
        state_0=state_0,
        eval_goals=state_g,
        params=params,
        goal=ObsGoal(obs={key: arr[:, None] for key, arr in obs_g.items()}),
        goal_H=ctx.goal_H,
        trajectories=None,
    )


def read_evaluation(path: str | Path) -> dict[str, Any]:
    """Read an evaluation YAML, resolving its independent artifact references."""
    path = Path(path)
    raw_config = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(raw_config, dict):
        raise ValueError("evaluation_path must contain an evaluation YAML mapping")
    config: dict[str, Any] = plain_metadata(raw_config)
    for reference in [config["environment"], config["goal"], *config.get("trajectories", [])]:
        if "path" in reference:
            reference["path"] = str(path.parent / reference["path"])
    return config


def evaluation_environment(config: Mapping[str, Any]) -> EnvConfig:
    reference = config["environment"]
    environment = EnvConfig.load(reference["path"])
    if environment.digest != reference["sha256"]:
        raise ValueError("The evaluation's environment config has changed since it was saved")
    return environment


def _checked_path(reference: Mapping[str, str]) -> Path:
    path = Path(reference["path"])
    if file_digest(path) != reference["sha256"]:
        raise ValueError(f"Evaluation data has changed: {path}")
    return path


def from_file(ctx: TaskContext) -> dict[str, Any]:
    if ctx.evaluation_path is None:
        raise ValueError("task_source='file' requires evaluation_path")
    if ctx.env_kwargs_override:
        raise ValueError("Saved goals cannot accept env_kwargs_override; prepare new goals")
    config = read_evaluation(ctx.evaluation_path)
    if evaluation_environment(config) != ctx.environment:
        raise ValueError("Evaluation environment config mismatch")
    goal_config = config["goal"]
    goal: Goal
    if goal_config["type"] == "obs":
        with np.load(_checked_path(goal_config), allow_pickle=False) as data:
            goal = ObsGoal({Modality(key): data[key] for key in data.files})
    elif goal_config["type"] == "text":
        goal = TextGoal(goal_config["text"])
    else:
        raise ValueError(f"Unknown goal format {goal_config['type']!r}")
    return dict(
        state_0=np.asarray(config["state_0"], dtype=config["state_0_dtype"]),
        eval_goals=np.asarray(config["eval_goals"], dtype=config["eval_goals_dtype"]),
        params=config["params"],
        seeds=config["seeds"],
        goal=goal,
        goal_H=config["goal_H"],
        trajectories=(
            [Trajectory.load(_checked_path(ref)) for ref in config["trajectories"]]
            if ctx.load_trajectories and config.get("trajectories")
            else None
        ),
    )


def save_evaluation(
    path: str | Path,
    *,
    environment: EnvConfig,
    state_0: np.ndarray,
    eval_goals: np.ndarray,
    params: list[dict[str, Any]],
    seeds: Sequence[int],
    goal: Goal,
    goal_H: int,
    trajectories: Sequence[Trajectory] | None = None,
    save_trajectories: bool = False,
) -> None:
    """Save reset/evaluation config; keep long observations and recordings in NPZs."""
    if not isinstance(goal, ObsGoal | TextGoal):
        raise TypeError(f"Cannot serialize goal format {type(goal).__name__}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env_path = path.parent / f"env-{environment.digest}.yaml"
    environment.save(env_path)
    config: dict[str, Any] = dict(
        environment={"path": env_path.name, "sha256": environment.digest},
        state_0=state_0.tolist(),
        state_0_dtype=state_0.dtype.str,
        eval_goals=eval_goals.tolist(),
        eval_goals_dtype=eval_goals.dtype.str,
        params=params,
        seeds=list(seeds),
        goal_H=goal_H,
    )
    if isinstance(goal, ObsGoal):
        goal_path = path.with_name(f"{path.stem}.goal.npz")
        arrays: dict[str, Any] = {key.value: value for key, value in goal.obs.items()}
        np.savez(goal_path, **arrays)
        config["goal"] = dict(type="obs", path=goal_path.name, sha256=file_digest(goal_path))
    else:
        config["goal"] = dict(type="text", text=goal.text)
    if save_trajectories and trajectories is not None:
        directory = path.with_name(f"{path.stem}.trajectories")
        directory.mkdir(exist_ok=True)
        references = []
        for index, trajectory in enumerate(trajectories):
            traj_path = directory / f"{index:06d}.npz"
            trajectory.save(traj_path)
            references.append(
                dict(path=str(traj_path.relative_to(path.parent)), sha256=file_digest(traj_path))
            )
        config["trajectories"] = references
    OmegaConf.save(OmegaConf.create(plain_metadata(config)), path)


def trajectory_goals(trajectories: Sequence[Trajectory]) -> dict[str, Any]:
    """Read reset states, captured goals, and reference actions from selected intervals."""
    if not trajectories or any(traj.states is None for traj in trajectories):
        raise ValueError("Goal-state evaluation requires nonempty trajectories with states")
    first = trajectories[0]
    if any(traj.observations.keys() != first.observations.keys() for traj in trajectories):
        raise ValueError("Trajectories must have the same observation channels")
    states = [traj.states for traj in trajectories if traj.states is not None]
    return dict(
        state_0=np.stack([state[0] for state in states]),
        eval_goals=np.stack([state[-1] for state in states]),
        params=[traj.params for traj in trajectories],
        goal=ObsGoal(
            {
                key: np.stack([traj.observations[key][-1:] for traj in trajectories])
                for key in first.observations
            }
        ),
        goal_H=len(first.actions),
        trajectories=list(trajectories),
    )


def from_trajectories(ctx: TaskContext) -> dict[str, Any]:
    """Bind recorded trajectory endpoints to an environment, without replay."""
    if len(ctx.trajectory_paths) != ctx.n_evals:
        raise ValueError("task_source='trajectories' requires one trajectory_path per evaluation")
    if ctx.env_kwargs_override:
        raise ValueError(
            "Recorded goal frames cannot accept env_kwargs_override; replay a new task"
        )
    return trajectory_goals(
        [
            Trajectory.load(path).select(ctx.trajectory_start, ctx.trajectory_start + ctx.goal_H)
            for path in ctx.trajectory_paths
        ]
    )


def from_segments(ctx: TaskContext) -> dict[str, Any]:
    """Legacy self-produced segment pickles: adapt actions, then record a replay."""
    if ctx.segments_path is None:
        raise ValueError("task_source='segments' requires segments_path")
    # SECURITY: pickle executes code on load — self-produced files only (docs/tbd.md #5).
    with open(ctx.segments_path, "rb") as stream:
        data = pickle.load(stream)
    segments = data["segments"]
    if len(segments) < ctx.n_evals:
        raise ValueError(f"Need {ctx.n_evals} segments, found {len(segments)}")
    chosen = random.Random(ctx.seed).sample(segments, ctx.n_evals)
    init_states = np.array([segment["states"][0] for segment in chosen])
    if (
        ctx.environment.name in ("pusht", "pushobj")
        and ctx.environment.kwargs.get("with_velocity", True)
        and init_states.shape[-1] == 5
    ):
        init_states = np.pad(init_states, ((0, 0), (0, 2)))
    actions = np.stack([np.asarray(segment["actions"], dtype=np.float32) for segment in chosen])
    if actions.shape[1] != data["traj_len"]:
        raise ValueError("Segment action count does not match traj_len")
    params = [
        ctx.episode_params({"shape": segment["shape"]} if "shape" in segment else {})
        for segment in chosen
    ]
    action_scale = 100.0 if ctx.environment.name in ("pusht", "pushobj") else 1.0
    return _replay(ctx, init_states, actions / action_scale, params)


TASK_SOURCES = {
    "dset": from_dset,
    "random_action": from_random_action,
    "random_state": from_random_state,
    "file": from_file,
    "segments": from_segments,
    "trajectories": from_trajectories,
}


def prepare_episode(task_source: str, ctx: TaskContext) -> dict[str, Any]:
    if task_source not in TASK_SOURCES:
        raise ValueError(f"Unknown task_source '{task_source}'. Choose from: {list(TASK_SOURCES)}")
    if ctx.n_evals != ctx.env.num_envs or len(ctx.eval_seed) != ctx.n_evals:
        raise ValueError("Task batch size, vector environment size, and seed count must match")
    inputs = TASK_SOURCES[task_source](ctx)
    inputs.setdefault("seeds", ctx.eval_seed)
    state_0 = numeric_array(inputs["state_0"], name="state_0")
    eval_goals = numeric_array(inputs["eval_goals"], name="eval_goals")
    if state_0.ndim != 2 or eval_goals.shape != state_0.shape:
        raise ValueError("Reset states and evaluation goals must have matching (B, S) shapes")
    if len(state_0) != ctx.n_evals or ctx.n_evals == 0:
        raise ValueError(f"Found {len(state_0)} episodes; requested n_evals={ctx.n_evals}")
    if len(inputs["params"]) != ctx.n_evals or len(inputs["seeds"]) != ctx.n_evals:
        raise ValueError("Evaluation needs one params mapping and seed per episode")
    if inputs["goal_H"] <= 0:
        raise ValueError("goal_H must be positive")
    goal = inputs["goal"]
    if isinstance(goal, ObsGoal) and any(len(value) != ctx.n_evals for value in goal.obs.values()):
        raise ValueError("Goal observations must match the evaluation batch size")
    trajectories = inputs["trajectories"]
    if trajectories is not None and (
        len(trajectories) != ctx.n_evals
        or any(len(traj.actions) != inputs["goal_H"] for traj in trajectories)
    ):
        raise ValueError("Reference trajectories must have one goal_H interval per episode")
    return inputs

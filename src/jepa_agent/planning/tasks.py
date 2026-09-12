"""Environment-bound tasks, optionally selected from reusable trajectories.

Dataset sources keep their legacy RNG order and replay actions to construct a
goal. Recorded-trajectory tasks select existing frames without replay. Portable
tasks save reset inputs and captured goal frames; demonstrations are separate,
optional trajectory files.
"""

import pickle
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
import torch

from jepa_agent._serialization import plain_metadata
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.trajectory import Trajectory
from jepa_agent.envs.config import EnvConfig
from jepa_agent.envs.vector import VectorAgentEnv
from jepa_agent.goals import ObsGoal
from jepa_agent.planning.task_spec import TaskSpec


class _TrajDatasetLike(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[dict, torch.Tensor, torch.Tensor, dict]: ...

    def get_seq_length(self, idx: int) -> int: ...


@dataclass
class TaskContext:
    """Task preparation inputs; runtime configuration is not part of saved data."""

    dset: _TrajDatasetLike
    env: VectorAgentEnv
    environment: EnvConfig
    preprocessor: Preprocessor
    eval_seed: list[int]
    n_evals: int
    goal_H: int
    seed: int
    task_spec_path: str | None = None
    segments_path: str | None = None
    env_kwargs_override: Mapping[str, Any] = field(default_factory=dict)
    trajectory_paths: Sequence[str] = ()
    trajectory_start: int = 0
    load_task_trajectories: bool = False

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
) -> TaskSpec:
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
    task = TaskSpec.from_trajectories(
        environment=ctx.environment, trajectories=trajectories, seeds=ctx.eval_seed
    )
    # PushT ticks physics during reset; repeat the original reset input rather
    # than resetting to the already-ticked first state of the recording.
    return replace(task, state_0=init_states)


def _replay_from_dset(ctx: TaskContext, randomize_actions: bool) -> TaskSpec:
    states, actions, params = _sample_traj_segment_from_dset(ctx, traj_len=ctx.goal_H + 1)
    stacked_actions = torch.stack(actions)
    if randomize_actions:
        stacked_actions = torch.randn_like(stacked_actions)
    exec_actions = ctx.preprocessor.denormalize_actions(stacked_actions).cpu().numpy()
    return _replay(ctx, np.stack([state[0] for state in states]), exec_actions, params)


def from_dset(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=False)


def from_random_action(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=True)


def from_random_state(ctx: TaskContext) -> TaskSpec:
    """Sample under the episode's resolved layout, independent of prior resets."""
    _states, _actions, params = _sample_traj_segment_from_dset(ctx, traj_len=2)
    state_0 = ctx.env.sample_random_start_state(ctx.eval_seed, params)
    state_g = ctx.env.sample_random_goal_state(ctx.eval_seed, state_0, params)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)
    return TaskSpec(
        environment=ctx.environment,
        state_0=state_0,
        state_g=state_g,
        params=params,
        goal=ObsGoal(obs={key: arr[:, None] for key, arr in obs_g.items()}),
        goal_H=ctx.goal_H,
        seeds=ctx.eval_seed,
    )


def from_file(ctx: TaskContext) -> TaskSpec:
    if ctx.task_spec_path is None:
        raise ValueError("task_source='file' requires task_spec_path")
    if ctx.env_kwargs_override:
        raise ValueError("A saved task cannot accept env_kwargs_override; prepare a new task")
    return TaskSpec.load(
        ctx.task_spec_path, ctx.environment, load_trajectories=ctx.load_task_trajectories
    )


def from_trajectories(ctx: TaskContext) -> TaskSpec:
    """Bind recorded trajectory endpoints to an environment, without replay."""
    if len(ctx.trajectory_paths) != ctx.n_evals:
        raise ValueError("task_source='trajectories' requires one trajectory_path per evaluation")
    if ctx.env_kwargs_override:
        raise ValueError(
            "Recorded goal frames cannot accept env_kwargs_override; replay a new task"
        )
    return TaskSpec.from_trajectories(
        environment=ctx.environment,
        trajectories=[Trajectory.load(path) for path in ctx.trajectory_paths],
        starts=[ctx.trajectory_start] * ctx.n_evals,
        goals=[ctx.trajectory_start + ctx.goal_H] * ctx.n_evals,
        seeds=ctx.eval_seed,
    )


def from_segments(ctx: TaskContext) -> TaskSpec:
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


def prepare_task_spec(task_source: str, ctx: TaskContext) -> TaskSpec:
    if task_source not in TASK_SOURCES:
        raise ValueError(f"Unknown task_source '{task_source}'. Choose from: {list(TASK_SOURCES)}")
    if ctx.n_evals != ctx.env.num_envs or len(ctx.eval_seed) != ctx.n_evals:
        raise ValueError("Task batch size, vector environment size, and seed count must match")
    task = TASK_SOURCES[task_source](ctx)
    if len(task.state_0) != ctx.n_evals:
        raise ValueError(f"Task has {len(task.state_0)} episodes; requested n_evals={ctx.n_evals}")
    return task

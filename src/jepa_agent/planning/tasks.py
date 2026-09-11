"""Evaluation-task sampling: the (init, goal) pairs a planning run is scored on.

Each source is a function ``(GoalContext) -> PlanTargets`` registered in
``GOAL_SOURCES``; adding a suite-specific source (e.g. maze BFS-distance goals)
is one new entry. RNG call order inside each source is load-bearing for
reproducing evaluation sets — do not reorder sampling calls.

Visual corruption is NOT applied here: when the env was built with a corruption,
its observations (including the goal images rendered below) already come
corrupted from the env-boundary wrapper.
"""

import pickle
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from einops import rearrange

from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.core import ObsDict
from jepa_agent.envs.vector import VectorAgentEnv


@dataclass
class PlanTargets:
    """Initial and goal conditions for a batch of planning episodes."""

    obs_0: ObsDict
    """(b, 1, ...) initial observations."""

    obs_g: ObsDict
    """(b, 1, ...) goal observations."""

    state_0: np.ndarray
    state_g: np.ndarray

    params: list[dict[str, Any]]
    """One mapping per episode of per-episode env knobs, passed to
    ``env.reset(**params)``: the dataset trajectory's own settings (e.g. a
    PushObj block shape, a two-room layout) plus any eval-time override, so the
    targets render under the same world they were sampled from."""

    gt_actions: torch.Tensor | None
    """(b, t, frameskip * action_dim) normalized actions that reach the goal,
    when the source knows them (dset/segments); used for debug warm starts."""

    goal_H: int
    """Env-step horizon; sources loading pre-sampled targets override the config value."""

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "obs_0": self.obs_0,
                    "obs_g": self.obs_g,
                    "state_0": self.state_0,
                    "state_g": self.state_g,
                    "params": self.params,
                    "gt_actions": self.gt_actions,
                    "goal_H": self.goal_H,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "PlanTargets":
        # SECURITY: pickle executes arbitrary code on load — only load
        # self-produced files (docs/tbd.md #5).
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(
            obs_0=data["obs_0"],
            obs_g=data["obs_g"],
            state_0=data["state_0"],
            state_g=data["state_g"],
            params=data.get("params") or [{} for _ in range(len(data["state_0"]))],
            gt_actions=data["gt_actions"],
            goal_H=data["goal_H"],
        )


class _TrajDatasetLike(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[dict, torch.Tensor, torch.Tensor, dict]: ...

    def get_seq_length(self, idx: int) -> int: ...


@dataclass
class GoalContext:
    """Everything a goal source may need to build :class:`PlanTargets`."""

    dset: _TrajDatasetLike
    env: VectorAgentEnv
    env_name: str
    preprocessor: Preprocessor
    eval_seed: list[int]
    n_evals: int
    goal_H: int
    frameskip: int
    seed: int
    goal_file_path: str | None = None
    segments_path: str | None = None
    env_kwargs_override: Mapping[str, Any] = field(default_factory=dict)


def _sample_traj_segment_from_dset(
    ctx: GoalContext, traj_len: int
) -> tuple[list[dict], list[np.ndarray], list[torch.Tensor], list[dict]]:
    """Sample ``n_evals`` segments of ``traj_len`` frames via the global RNG."""
    states = []
    actions = []
    observations = []
    params = []

    # Check if any trajectory is long enough (get_seq_length answers without
    # loading — indexing the dataset decodes every episode's video, twice)
    if not any(ctx.dset.get_seq_length(i) >= traj_len for i in range(len(ctx.dset))):
        raise ValueError("No trajectory in the dataset is long enough.")

    # sample init_states from dset
    for _ in range(ctx.n_evals):
        max_offset = -1
        while max_offset < 0:  # filter out traj that are not long enough
            traj_id = random.randint(0, len(ctx.dset) - 1)
            obs, act, state, traj_params = ctx.dset[traj_id]
            max_offset = obs["visual"].shape[0] - traj_len
        state_np = state.numpy()
        offset = random.randint(0, max_offset)
        obs = {key: arr[offset : offset + traj_len] for key, arr in obs.items()}
        state_np = state_np[offset : offset + traj_len]
        act = act[offset : offset + ctx.goal_H]
        actions.append(act)
        states.append(state_np)
        observations.append(obs)
        params.append(dict(traj_params))
    return observations, states, actions, params


def _replay_from_dset(ctx: GoalContext, randomize_actions: bool) -> PlanTargets:
    """Replay dataset (or random) actions in the env; endpoints become init/goal."""
    _observations, states, actions, params = _sample_traj_segment_from_dset(
        ctx, traj_len=ctx.goal_H + 1
    )
    init_state = np.array([x[0] for x in states])
    stacked_actions = torch.stack(actions)
    if randomize_actions:
        stacked_actions = torch.randn_like(stacked_actions)
    wm_actions = rearrange(stacked_actions, "b (t f) d -> b t (f d)", f=ctx.frameskip)
    exec_actions = ctx.preprocessor.denormalize_actions(stacked_actions)
    # replay the actions in the env; the endpoints become the episode's init and goal
    obs_0, _ = ctx.env.reset(ctx.eval_seed, init_state, params)
    obses, replayed = ctx.env.step(exec_actions.numpy())
    return PlanTargets(
        obs_0={key: np.expand_dims(arr, axis=1) for key, arr in obs_0.items()},
        obs_g={key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()},
        state_0=init_state,
        state_g=replayed[:, -1],
        params=params,
        gt_actions=wm_actions,
        goal_H=ctx.goal_H,
    )


def from_dset(ctx: GoalContext) -> PlanTargets:
    return _replay_from_dset(ctx, randomize_actions=False)


def from_random_action(ctx: GoalContext) -> PlanTargets:
    return _replay_from_dset(ctx, randomize_actions=True)


def from_random_state(ctx: GoalContext) -> PlanTargets:
    """Random start states from the env's start distribution and goals from its
    task distribution; the dataset only provides the per-episode params
    (sampled trajectories' world settings)."""
    _observations, _states, _actions, params = _sample_traj_segment_from_dset(ctx, traj_len=2)

    state_0 = ctx.env.sample_random_start_state(ctx.eval_seed)
    state_g = ctx.env.sample_random_goal_state(ctx.eval_seed, state_0)
    obs_0, _ = ctx.env.reset(ctx.eval_seed, state_0, params)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)

    return PlanTargets(
        obs_0={key: np.expand_dims(arr, axis=1) for key, arr in obs_0.items()},
        obs_g={key: np.expand_dims(arr, axis=1) for key, arr in obs_g.items()},
        state_0=state_0,
        state_g=state_g,
        params=params,
        gt_actions=None,
        goal_H=ctx.goal_H,
    )


def from_file(ctx: GoalContext) -> PlanTargets:
    """Reload targets previously dumped by :meth:`PlanTargets.save`."""
    if ctx.goal_file_path is None:
        raise ValueError("goal_source='file' requires goal_file_path")
    return PlanTargets.load(ctx.goal_file_path)


def _apply_color_overrides(params: list[dict[str, Any]], overrides: Mapping[str, Any]) -> None:
    """Force eval-time color overrides for block, agent, and goal into every
    episode's params (keys ``color``/``agent_color``/``goal_color``)."""
    block_color = overrides.get("color")
    agent_color = overrides.get("agent_color")
    goal_color = overrides.get("goal_color")
    if not block_color and not agent_color and not goal_color:
        return
    for ei in params:
        if block_color:
            ei["color"] = block_color
        if agent_color:
            ei["agent_color"] = agent_color
        if goal_color:
            ei["goal_color"] = goal_color


def from_segments(ctx: GoalContext) -> PlanTargets:
    """Load pre-sampled segments (init state + actions), replay in env to get observations."""
    if ctx.segments_path is None:
        raise ValueError("goal_source='segments' requires segments_path")
    # SECURITY: pickle executes code on load — self-produced files only
    # (see PlanTargets.load).
    with open(ctx.segments_path, "rb") as f:
        data = pickle.load(f)
    segments = data["segments"]
    goal_H = data["traj_len"]

    rng = random.Random(ctx.seed)
    chosen = rng.sample(segments, min(ctx.n_evals, len(segments)))

    # Pad 5-dim states to 7-dim (add zero velocities) if needed
    raw_init = np.array([s["states"][0] for s in chosen])
    if raw_init.shape[-1] == 5:
        init_states = np.zeros((len(chosen), 7), dtype=np.float32)
        init_states[:, :5] = raw_init
    else:
        init_states = raw_init
    seg_actions = torch.stack([torch.tensor(s["actions"], dtype=torch.float32) for s in chosen])

    params: list[dict[str, Any]] = [{"shape": s["shape"]} if "shape" in s else {} for s in chosen]
    _apply_color_overrides(params, ctx.env_kwargs_override or {})

    # PushT/PushObj store actions in pixel-space.
    action_scale = 100.0 if ctx.env_name in ("pusht", "pushobj") else 1.0
    env_actions = seg_actions.numpy() / action_scale
    obs_0, _ = ctx.env.reset(ctx.eval_seed, init_states, params)
    obses, replayed = ctx.env.step(env_actions)

    # stored = denorm * action_scale, denorm = norm * std + mean
    denorm = seg_actions / action_scale
    normed = (denorm - ctx.preprocessor.action_mean) / ctx.preprocessor.action_std
    if normed.shape[1] % ctx.frameskip == 0:
        gt_actions = rearrange(normed, "b (t f) d -> b t (f d)", f=ctx.frameskip)
    else:
        gt_actions = None

    return PlanTargets(
        obs_0={key: np.expand_dims(arr, axis=1) for key, arr in obs_0.items()},
        obs_g={key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()},
        state_0=init_states,
        state_g=replayed[:, -1],
        params=params,
        gt_actions=gt_actions,
        goal_H=goal_H,
    )


GOAL_SOURCES = {
    "dset": from_dset,
    "random_action": from_random_action,
    "random_state": from_random_state,
    "file": from_file,
    "segments": from_segments,
}


def prepare_targets(goal_source: str, ctx: GoalContext) -> PlanTargets:
    if goal_source not in GOAL_SOURCES:
        raise ValueError(f"Unknown goal_source '{goal_source}'. Choose from: {list(GOAL_SOURCES)}")
    return GOAL_SOURCES[goal_source](ctx)

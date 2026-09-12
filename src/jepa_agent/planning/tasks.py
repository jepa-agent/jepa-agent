"""Evaluation tasks: the (start, goal) pairs a planning run is scored on.

A :class:`TaskSpec` is data — start and goal states, each episode's world
settings, and the goal as the agent is shown it. A task source is a function
``(TaskContext) -> TaskSpec`` registered in ``TASK_SOURCES``. Three sources
create tasks on the spot (``dset`` and ``random_action`` replay actions from a
dataset start; ``random_state`` draws from the env's own start and task
distributions), two load them (``segments`` from pre-sampled segment files,
``file`` from the spec an earlier run saved). Adding a suite-specific source
(e.g. maze BFS-distance goals) is one new entry. RNG call order inside each
source is load-bearing for reproducing evaluation sets — do not reorder
sampling calls.

Visual corruption is NOT applied here: when the env was built with a corruption,
its observations (including the goal images rendered below) already come
corrupted from the env-boundary wrapper.
"""

import json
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

_OBS_G_PREFIX = "obs_g."


@dataclass
class TaskSpec:
    """A batch of planning tasks: where each episode starts, what it must reach,
    and under which world settings.

    The states are privileged — the env judges each episode against
    ``state_g`` — and ``obs_g`` is the goal as the agent sees it. There is no
    start observation: the episode starts from the frame its own reset emits.
    """

    env_name: str
    """The env these states belong to; :meth:`load` refuses another env's spec."""

    state_0: np.ndarray
    """(b, S) start states, restored with ``env.reset(seeds, state_0, params)``."""

    state_g: np.ndarray
    """(b, S) goal states: the ``task`` the env's ``evaluate`` judges against."""

    params: list[dict[str, Any]]
    """One mapping per episode of per-episode env knobs, passed to
    ``env.reset(**params)``: the dataset trajectory's own settings (e.g. a
    PushObj block shape, a two-room layout) plus any eval-time override, so the
    tasks are restored under the same world they were sampled from."""

    obs_g: ObsDict
    """(b, 1, ...) goal observations: the frames the sim emitted at ``state_g``.
    Kept rather than re-rendered because a sim's ``reset`` need not reproduce a
    frame it emitted mid-trajectory (PushT ticks physics once on reset, which
    moves an agent that has velocity)."""

    goal_H: int
    """Env-step horizon; sources loading pre-sampled tasks override the config value."""

    gt_actions: torch.Tensor | None
    """(b, t, frameskip * action_dim) normalized actions that reach the goal,
    when the source knows them (dset/segments); used for debug warm starts."""

    def save(self, path: str | Path) -> None:
        """Write an ``.npz`` (arrays plus a JSON ``meta`` entry); no pickle."""
        meta = {"env_name": self.env_name, "goal_H": self.goal_H, "params": self.params}
        arrays: dict[str, Any] = {
            "meta": json.dumps(meta, default=_json_scalar),
            "state_0": self.state_0,
            "state_g": self.state_g,
        }
        arrays |= {_OBS_G_PREFIX + key: np.asarray(val) for key, val in self.obs_g.items()}
        if self.gt_actions is not None:
            arrays["gt_actions"] = self.gt_actions.detach().cpu().numpy()
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, env_name: str) -> "TaskSpec":
        """Read a spec :meth:`save` wrote, refusing one made for another env."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["env_name"] != env_name:
                raise ValueError(
                    f"{path} holds tasks for env '{meta['env_name']}', not '{env_name}'"
                )
            return cls(
                env_name=meta["env_name"],
                state_0=data["state_0"],
                state_g=data["state_g"],
                params=meta["params"],
                obs_g={
                    key.removeprefix(_OBS_G_PREFIX): data[key]
                    for key in data.files
                    if key.startswith(_OBS_G_PREFIX)
                },
                goal_H=int(meta["goal_H"]),
                gt_actions=(
                    torch.from_numpy(data["gt_actions"]) if "gt_actions" in data.files else None
                ),
            )


def _json_scalar(obj: Any) -> Any:
    """JSON hook for the numpy scalars dataset params may carry."""
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


class _TrajDatasetLike(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[dict, torch.Tensor, torch.Tensor, dict]: ...

    def get_seq_length(self, idx: int) -> int: ...


@dataclass
class TaskContext:
    """Everything a task source may need to build a :class:`TaskSpec`."""

    dset: _TrajDatasetLike
    env: VectorAgentEnv
    env_name: str
    preprocessor: Preprocessor
    eval_seed: list[int]
    n_evals: int
    goal_H: int
    frameskip: int
    seed: int
    task_spec_path: str | None = None
    segments_path: str | None = None
    env_kwargs_override: Mapping[str, Any] = field(default_factory=dict)


def _sample_traj_segment_from_dset(
    ctx: TaskContext, traj_len: int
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


def _replay_from_dset(ctx: TaskContext, randomize_actions: bool) -> TaskSpec:
    """Replay dataset (or random) actions in the env; the endpoint becomes the goal."""
    _observations, states, actions, params = _sample_traj_segment_from_dset(
        ctx, traj_len=ctx.goal_H + 1
    )
    init_state = np.array([x[0] for x in states])
    stacked_actions = torch.stack(actions)
    if randomize_actions:
        stacked_actions = torch.randn_like(stacked_actions)
    wm_actions = rearrange(stacked_actions, "b (t f) d -> b t (f d)", f=ctx.frameskip)
    exec_actions = ctx.preprocessor.denormalize_actions(stacked_actions)
    ctx.env.reset(ctx.eval_seed, init_state, params)
    obses, replayed = ctx.env.step(exec_actions.numpy())
    return TaskSpec(
        env_name=ctx.env_name,
        state_0=init_state,
        state_g=replayed[:, -1],
        params=params,
        obs_g={key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()},
        goal_H=ctx.goal_H,
        gt_actions=wm_actions,
    )


def from_dset(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=False)


def from_random_action(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=True)


def from_random_state(ctx: TaskContext) -> TaskSpec:
    """Random start states from the env's start distribution and goals from its
    task distribution; the dataset only provides the per-episode params
    (sampled trajectories' world settings)."""
    _observations, _states, _actions, params = _sample_traj_segment_from_dset(ctx, traj_len=2)

    state_0 = ctx.env.sample_random_start_state(ctx.eval_seed)
    state_g = ctx.env.sample_random_goal_state(ctx.eval_seed, state_0)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)

    return TaskSpec(
        env_name=ctx.env_name,
        state_0=state_0,
        state_g=state_g,
        params=params,
        obs_g={key: np.expand_dims(arr, axis=1) for key, arr in obs_g.items()},
        goal_H=ctx.goal_H,
        gt_actions=None,
    )


def from_file(ctx: TaskContext) -> TaskSpec:
    """Reload the spec an earlier run saved with :meth:`TaskSpec.save`."""
    if ctx.task_spec_path is None:
        raise ValueError("task_source='file' requires task_spec_path")
    return TaskSpec.load(ctx.task_spec_path, ctx.env_name)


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


def from_segments(ctx: TaskContext) -> TaskSpec:
    """Load pre-sampled segments (init state + actions), replay in env to get observations."""
    if ctx.segments_path is None:
        raise ValueError("task_source='segments' requires segments_path")
    # SECURITY: pickle executes code on load — self-produced files only
    # (docs/tbd.md #5).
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
    ctx.env.reset(ctx.eval_seed, init_states, params)
    obses, replayed = ctx.env.step(env_actions)

    # stored = denorm * action_scale, denorm = norm * std + mean
    denorm = seg_actions / action_scale
    normed = (denorm - ctx.preprocessor.action_mean) / ctx.preprocessor.action_std
    if normed.shape[1] % ctx.frameskip == 0:
        gt_actions = rearrange(normed, "b (t f) d -> b t (f d)", f=ctx.frameskip)
    else:
        gt_actions = None

    return TaskSpec(
        env_name=ctx.env_name,
        state_0=init_states,
        state_g=replayed[:, -1],
        params=params,
        obs_g={key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()},
        goal_H=goal_H,
        gt_actions=gt_actions,
    )


TASK_SOURCES = {
    "dset": from_dset,
    "random_action": from_random_action,
    "random_state": from_random_state,
    "file": from_file,
    "segments": from_segments,
}


def prepare_task_spec(task_source: str, ctx: TaskContext) -> TaskSpec:
    if task_source not in TASK_SOURCES:
        raise ValueError(f"Unknown task_source '{task_source}'. Choose from: {list(TASK_SOURCES)}")
    return TASK_SOURCES[task_source](ctx)

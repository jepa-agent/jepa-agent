"""Evaluation tasks: the (start, goal) pairs a planning run is scored on.

A :class:`TaskSpec` is data — start and goal states, each episode's world
settings, and the goal as the agent is shown it. A task source is a function
``(TaskContext) -> TaskSpec`` registered in ``TASK_SOURCES``. Four sources
create tasks on the spot (``dset`` and ``random_action`` replay actions from a
dataset start; ``dset_final`` takes an episode's start and its last frame;
``random_state`` draws from the env's own start and task distributions), two
load them (``segments`` from pre-sampled segment files,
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from einops import rearrange

from jepa_agent.agents.base import Goal, ObsGoal, TextGoal
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.traj_dataset import TrajDataset, resolve_episode
from jepa_agent.envs.core import Task
from jepa_agent.envs.vector import VectorAgentEnv
from jepa_agent.hub import resolve_hub_file

_GOAL_PREFIX = "goal."  # npz keys of an ObsGoal's arrays


@dataclass
class TaskSpec:
    """The B planning tasks a run is scored on, one per episode: where each
    starts, what it must reach, and under which world settings. Every array
    field has a leading axis of B, ``params`` has B entries, and ``len(spec)``
    is B; a mismatch fails at construction.

    ``state_g`` is privileged — the env judges each episode against it through
    ``evaluate(state, task)`` — and ``goal`` is the same target as the agent is
    shown. There is no start observation: the episode starts from the frame its
    own reset emits.
    """

    env_name: str
    """The env these states belong to; :meth:`load` refuses another env's spec."""

    state_0: np.ndarray
    """(B, S) start states, restored with ``env.reset(seeds, state_0, params)``."""

    params: list[dict[str, Any]]
    """One mapping per episode of per-episode env knobs, passed to
    ``env.reset(**params)``: the dataset trajectory's own settings (e.g. a
    PushObj block shape, a two-room layout) plus any eval-time override, so the
    tasks are restored under the same world they were sampled from."""

    state_g: np.ndarray | None
    """(B, S) goal states, the ``task`` the env's ``evaluate`` judges against;
    ``None`` for an env that judges by itself (its success lives in the state)."""

    goal: Goal | None
    """What the agent is shown. Today an ``ObsGoal`` of the ``(B, 1, ...)``
    frames the sim emitted at ``state_g``, kept rather than re-rendered because
    a sim's ``reset`` need not reproduce a frame it emitted mid-trajectory
    (PushT ticks physics once on reset, which moves an agent that has
    velocity); a ``TextGoal`` later; ``None`` for an agent that needs no
    target."""

    goal_H: int
    """Env-step horizon. ``segments`` sets it to the segment length; ``file`` takes
    the run's config value, so one task file serves every horizon."""

    gt_actions: torch.Tensor | None
    """(B, t, frameskip * action_dim) normalized actions that reach the goal,
    when the source knows them (dset/segments); used for debug warm starts."""

    def __post_init__(self) -> None:
        self.params = [_plain_params(p) for p in self.params]
        self.state_0 = np.asarray(self.state_0)
        if self.state_0.ndim != 2:
            raise ValueError(f"state_0 must be (B, S); got shape {self.state_0.shape}")
        batch = len(self.state_0)
        rows = {"params": len(self.params)}
        if self.state_g is not None:
            self.state_g = np.asarray(self.state_g)
            if self.state_g.shape != self.state_0.shape:
                raise ValueError(
                    f"state_g {self.state_g.shape} must match state_0 {self.state_0.shape}"
                )
        if isinstance(self.goal, ObsGoal):
            rows |= {_GOAL_PREFIX + key: len(val) for key, val in self.goal.obs.items()}
        if self.gt_actions is not None:
            rows["gt_actions"] = len(self.gt_actions)
        wrong = {name: n for name, n in rows.items() if n != batch}
        if wrong:
            raise ValueError(f"state_0 holds {batch} tasks but {wrong} have other row counts")

    def __len__(self) -> int:
        """B, the number of tasks."""
        return len(self.state_0)

    def rows(self) -> list[Task]:
        """One :class:`~jepa_agent.envs.core.Task` per episode, for the gym
        env; the stored ``(1, ...)`` goal frames become single frames."""
        # A TextGoal's text is not carried yet: the gym view shows the frame
        # rendered at state_g and judges state_g, and a text task without
        # state_g runs as free play. Text goals in the gym view are future work.
        goal = self.goal if isinstance(self.goal, ObsGoal) else None
        return [
            Task(
                state_0=self.state_0[i],
                state_g=self.state_g[i] if self.state_g is not None else None,
                params=self.params[i],
                goal_obs=(
                    {key: np.asarray(val)[i, 0] for key, val in goal.obs.items()}
                    if goal is not None
                    else None
                ),
            )
            for i in range(len(self))
        ]

    def save(self, path: str | Path) -> None:
        """Write a compressed ``.npz`` (arrays plus a JSON ``meta`` entry); no pickle."""
        meta = {"env_name": self.env_name, "goal_H": self.goal_H, "params": self.params}
        arrays: dict[str, Any] = {
            "meta": json.dumps(meta),  # params are plain values (see __post_init__)
            "state_0": self.state_0,
        }
        if self.state_g is not None:
            arrays["state_g"] = self.state_g
        if isinstance(self.goal, ObsGoal):
            arrays |= {_GOAL_PREFIX + key: np.asarray(val) for key, val in self.goal.obs.items()}
        elif isinstance(self.goal, TextGoal):
            arrays["goal_text"] = np.array(self.goal.text)
        elif self.goal is not None:
            raise TypeError(f"TaskSpec.save() has no format for {type(self.goal).__name__}")
        if self.gt_actions is not None:
            arrays["gt_actions"] = self.gt_actions.detach().cpu().numpy()
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, env_name: str) -> "TaskSpec":
        """Read a spec :meth:`save` wrote, refusing one made for another env."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["env_name"] != env_name:
                raise ValueError(
                    f"{path} holds tasks for env '{meta['env_name']}', not '{env_name}'"
                )
            goal: Goal | None
            obs_keys = [key for key in data.files if key.startswith(_GOAL_PREFIX)]
            if "goal_text" in data.files:
                goal = TextGoal(str(data["goal_text"]))
            elif obs_keys:
                goal = ObsGoal({key.removeprefix(_GOAL_PREFIX): data[key] for key in obs_keys})
            else:
                goal = None
            return cls(
                env_name=meta["env_name"],
                state_0=data["state_0"],
                params=meta["params"],
                state_g=data["state_g"] if "state_g" in data.files else None,
                goal=goal,
                goal_H=int(meta["goal_H"]),
                gt_actions=(
                    torch.from_numpy(data["gt_actions"]) if "gt_actions" in data.files else None
                ),
            )


def _plain_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Per-episode knobs as plain Python values, whatever the loader handed out.

    Dataset loaders return their per-trajectory params in their own currency
    (the two-room loader's wall and door are 0-d torch tensors, others give
    numpy scalars); the record stores them as data, so they must be JSON
    values here. Anything else is a loader bug and fails at construction.
    """
    plain: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, torch.Tensor | np.ndarray):
            value = value.item() if value.ndim == 0 else value.tolist()
        elif isinstance(value, np.generic):
            value = value.item()
        if not isinstance(value, str | int | float | bool | list | type(None)):
            raise TypeError(f"param {key!r} is a {type(value).__name__}, not a plain value")
        plain[key] = value
    return plain


@dataclass
class TaskContext:
    """Everything a task source may need to build a :class:`TaskSpec`."""

    dset: TrajDataset | None
    """The trajectory dataset the replaying sources sample from; ``None`` when
    the run only has normalization stats (the ``segments`` source)."""
    env: VectorAgentEnv
    env_name: str
    preprocessor: Preprocessor
    eval_seed: list[int]
    n_evals: int
    goal_H: int
    frameskip: int
    seed: int
    min_goal_distance: float = 0.0
    task_spec_path: str | None = None
    segments_path: str | None = None
    env_kwargs_override: Mapping[str, Any] = field(default_factory=dict)
    #: ``dset`` / ``random_action`` segment filters, judged by the env's
    #: :meth:`AgentEnv.measure` of a candidate segment against its own goal frame:
    #: every named measure of the start state at least its value
    #: (``{"goal_distance": 0.5}``), and every named measure's mean over the
    #: segment's frames at least its value (``{"contact": 0.2}``). With any filter
    #: set, a start the env already calls successful is rejected too. Both empty:
    #: unfiltered. ``random_action`` keeps the filtered segments and their starts
    #: but replays random actions, so its goals are not the recorded ones the
    #: filters judged.
    min_start_measures: Mapping[str, float] = field(default_factory=dict)
    min_mean_measures: Mapping[str, float] = field(default_factory=dict)


_MAX_SEGMENT_DRAWS = 10_000


def _named(measures: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    if name not in measures:
        raise ValueError(f"the env has no measure {name!r}; it reports {sorted(measures)}")
    return np.asarray(measures[name], dtype=np.float64)


def _passes_filters(
    ctx: TaskContext, segments: np.ndarray, params: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    """Which ``(n, T, S)`` candidate segments pass the context's filters: a start
    not already a success under the segment's goal (its last frame), every
    ``min_start_measures`` measure of the start at least its value, every
    ``min_mean_measures`` measure averaged over the frames at least its value.
    The env judges in groups of ``num_envs`` (one segment per member), the last
    group padded by repetition; before measuring, each member is reset to its
    segment's start and ``params`` (a PushT segment's block shape), since a
    measure may depend on the episode's knobs."""
    n, b = len(segments), ctx.env.num_envs
    keep = np.ones(n, dtype=bool)
    for lo in range(0, n, b):
        idx = np.arange(lo, min(lo + b, n))
        pad = np.concatenate([idx, np.full(b - len(idx), idx[-1])])
        group, goals = segments[pad], segments[pad, -1]
        keep[idx] &= ~ctx.env.evaluate(group[:, 0], goals)["success"][: len(idx)]
        if not (ctx.min_start_measures or ctx.min_mean_measures):
            continue
        ctx.env.reset(ctx.eval_seed, group[:, 0], [params[i] for i in pad])
        measures = ctx.env.measure(group, goals)  # {name: (b, T)}
        for name, floor in ctx.min_start_measures.items():
            keep[idx] &= _named(measures, name)[: len(idx), 0] >= floor
        for name, floor in ctx.min_mean_measures.items():
            keep[idx] &= _named(measures, name)[: len(idx)].mean(axis=1) >= floor
    return keep


def _read_segment(
    dset: TrajDataset, traj_id: int, offset: int, traj_len: int
) -> tuple[dict, torch.Tensor, torch.Tensor, dict]:
    """``(obs, actions, states, params)`` of one segment. Datasets with
    ``get_frames`` decode only the segment's frames, so memory follows the
    segments in use, not whole trajectories; the episode's params are read at
    its frame 0. Others index the whole trajectory and slice it."""
    ds: Any
    ds, i = resolve_episode(dset, traj_id)  # a split would not forward get_frames
    if not hasattr(ds, "get_frames"):
        obs, act, state, params = ds[i]
        window = slice(offset, offset + traj_len)
        return {k: v[window] for k, v in obs.items()}, act[window], state[window], params
    obs, act, state, params = ds.get_frames(i, range(offset, offset + traj_len))
    if offset:
        params = ds.get_frames(i, range(1))[3]
    return obs, act, state, params


def _sample_traj_segment_from_dset(
    ctx: TaskContext, traj_len: int
) -> tuple[list[dict], list[np.ndarray], list[torch.Tensor], list[dict]]:
    """Sample ``n_evals`` segments of ``traj_len`` frames via the global RNG.

    Segments are drawn without replacement, so no two tasks share a segment
    (a long trajectory may still lend several). With
    ``min_start_measures`` or ``min_mean_measures`` set, each candidate is judged
    against its own last frame as the goal (:func:`_passes_filters`); draws
    happen in rounds, one per still unfilled task, each task getting at most
    ``_MAX_SEGMENT_DRAWS`` draws.
    """
    dset = ctx.dset
    if dset is None:
        raise ValueError("this task source samples a trajectory dataset; the run has none")
    # Every (trajectory, offset) segment, from get_seq_length (it answers
    # without loading — indexing the dataset decodes every episode's video, twice)
    segment_ids = [
        (traj_id, offset)
        for traj_id in range(len(dset))
        for offset in range(dset.get_seq_length(traj_id) - traj_len + 1)
    ]
    if not segment_ids:
        raise ValueError("No trajectory in the dataset is long enough.")
    filtered = bool(ctx.min_start_measures or ctx.min_mean_measures)

    # Without replacement: one seeded permutation of the segments, each drawn at
    # most once, so no two tasks share a segment.
    order = iter(random.sample(segment_ids, len(segment_ids)))

    def draw() -> tuple[dict, torch.Tensor, torch.Tensor, dict]:
        try:
            traj_id, offset = next(order)
        except StopIteration:
            raise ValueError(
                f"{ctx.n_evals} tasks need as many distinct segments of {traj_len} frames "
                f"passing the filters (min_start_measures={dict(ctx.min_start_measures)}, "
                f"min_mean_measures={dict(ctx.min_mean_measures)}); the dataset's "
                f"{len(segment_ids)} segments ran out: ask for fewer tasks or relax them"
            ) from None
        return _read_segment(dset, traj_id, offset, traj_len)

    segments: list[tuple | None] = [None] * ctx.n_evals
    pending = list(range(ctx.n_evals))
    for _round in range(_MAX_SEGMENT_DRAWS):
        candidates = [draw() for _ in pending]
        if filtered:
            windows = np.stack([c[2].numpy() for c in candidates])
            keep = _passes_filters(ctx, windows, [dict(c[3]) for c in candidates])
        else:
            keep = np.ones(len(candidates), dtype=bool)
        still = []
        for slot, candidate, ok in zip(pending, candidates, keep, strict=True):
            if ok:
                segments[slot] = candidate
            else:
                still.append(slot)
        pending = still
        if not pending:
            break
    else:
        raise ValueError(
            f"no segment of {traj_len} frames passes the filters (start not already at the "
            f"goal, min_start_measures={dict(ctx.min_start_measures)}, "
            f"min_mean_measures={dict(ctx.min_mean_measures)}) in {_MAX_SEGMENT_DRAWS} draws "
            "per task; relax them"
        )

    states, actions, observations, params = [], [], [], []
    for segment in segments:
        assert segment is not None
        obs, act, state, traj_params = segment
        observations.append(obs)
        states.append(state.numpy())
        actions.append(act[: ctx.goal_H])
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
        goal=ObsGoal({key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()}),
        goal_H=ctx.goal_H,
        gt_actions=wm_actions,
    )


def from_dset(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=False)


def from_pointmaze_recorded(ctx: TaskContext) -> TaskSpec:
    """Render the recorded goal pose, including heading, at preskipped cadence."""
    dset: Any = ctx.dset
    if dset is None or getattr(dset, "stored_frameskip", None) != ctx.frameskip:
        raise ValueError("pointmaze_recorded requires the egocentric planning dataset loader")
    from jepa_agent.planning.pointmaze_sampling import recorded_pairs

    if ctx.frameskip <= 0 or ctx.goal_H <= 0 or ctx.goal_H % ctx.frameskip:
        raise ValueError("goal_H must be positive and divisible by frameskip")
    pairs = recorded_pairs(
        dset.states,
        [dset.get_seq_length(i) for i in range(len(dset))],
        goal_H=ctx.goal_H,
        frameskip=ctx.frameskip,
        min_goal_distance=ctx.min_goal_distance,
        n_evals=ctx.n_evals,
        rng=random,
    )
    steps = ctx.goal_H // ctx.frameskip
    starts = [dset.states[episode, start].numpy() for episode, start in pairs]
    goals = [dset.states[episode, start + steps].numpy() for episode, start in pairs]
    actions = [dset.actions[episode, start : start + steps] for episode, start in pairs]
    state_g = np.stack(goals)
    params: list[dict[str, Any]] = [{} for _ in starts]
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)
    return TaskSpec(
        env_name=ctx.env_name,
        state_0=np.stack(starts),
        state_g=state_g,
        params=params,
        goal=ObsGoal({key: arr[:, None] for key, arr in obs_g.items()}),
        goal_H=ctx.goal_H,
        gt_actions=torch.stack(actions),
    )


def from_random_action(ctx: TaskContext) -> TaskSpec:
    return _replay_from_dset(ctx, randomize_actions=True)


def from_dset_final(ctx: TaskContext) -> TaskSpec:
    """Start = a sampled episode's first frame; goal = its LAST real frame.

    Unlike :func:`from_dset` (a fixed ``goal_H``-ahead sub-goal from a random
    offset), this uses the whole episode: the goal is the task's true
    end-of-episode state, so the planner's target and the env's native success
    criterion refer to the same goal. The goal frames come from resetting the
    env at the recorded end states under each episode's params (per-episode
    real length via ``get_seq_length``, so padded tail frames are never used).
    ``goal_H`` stays the config's per-plan horizon.
    """
    if ctx.dset is None:
        raise ValueError("task_source='dset_final' samples a trajectory dataset; the run has none")
    starts, goals, params = [], [], []
    for _ in range(ctx.n_evals):
        traj_id = random.randint(0, len(ctx.dset) - 1)
        _obs, _act, state, traj_params = ctx.dset[traj_id]
        last = ctx.dset.get_seq_length(traj_id) - 1
        state_np = state.numpy()
        starts.append(state_np[0])
        goals.append(state_np[last])
        params.append(dict(traj_params))
    state_g = np.array(goals)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)
    return TaskSpec(
        env_name=ctx.env_name,
        state_0=np.array(starts),
        state_g=state_g,
        params=params,
        goal=ObsGoal({key: np.expand_dims(arr, axis=1) for key, arr in obs_g.items()}),
        goal_H=ctx.goal_H,
        gt_actions=None,
    )


def from_random_state(ctx: TaskContext) -> TaskSpec:
    """Random start states from the env's start distribution and goals from its
    task distribution, both under the sampled trajectories' per-episode params
    (the dataset's only contribution here: a two-room task crosses the
    episode's wall, not the constructor's). The segment filters do not apply:
    the drawn segment only lends its params."""
    unfiltered = replace(ctx, min_start_measures={}, min_mean_measures={})
    _observations, _states, _actions, params = _sample_traj_segment_from_dset(
        unfiltered, traj_len=2
    )

    state_0 = ctx.env.sample_random_start_state(ctx.eval_seed, params)
    state_g = ctx.env.sample_random_goal_state(ctx.eval_seed, state_0, params)
    obs_g, _ = ctx.env.reset(ctx.eval_seed, state_g, params)

    return TaskSpec(
        env_name=ctx.env_name,
        state_0=state_0,
        state_g=state_g,
        params=params,
        goal=ObsGoal({key: np.expand_dims(arr, axis=1) for key, arr in obs_g.items()}),
        goal_H=ctx.goal_H,
        gt_actions=None,
    )


def from_file(ctx: TaskContext) -> TaskSpec:
    """Reload the spec an earlier run saved with :meth:`TaskSpec.save`: a local
    path, or ``hf://<org>/<name>[@<revision>]/<file>`` for a file in a dataset
    repo. The run's ``goal_H`` replaces the file's, so the same tasks can be
    planned at any horizon."""
    if ctx.task_spec_path is None:
        raise ValueError("task_source='file' requires task_spec_path")
    spec = TaskSpec.load(resolve_hub_file(ctx.task_spec_path), ctx.env_name)
    return replace(spec, goal_H=ctx.goal_H)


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

    if len(segments) < ctx.n_evals:
        raise ValueError(
            f"{ctx.segments_path} holds {len(segments)} segments, fewer than n_evals={ctx.n_evals}"
        )
    chosen = random.Random(ctx.seed).sample(segments, ctx.n_evals)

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
        goal=ObsGoal({key: np.expand_dims(arr[:, -1], axis=1) for key, arr in obses.items()}),
        goal_H=goal_H,
        gt_actions=gt_actions,
    )


TASK_SOURCES = {
    "pointmaze_recorded": from_pointmaze_recorded,
    "dset": from_dset,
    "dset_final": from_dset_final,
    "random_action": from_random_action,
    "random_state": from_random_state,
    "file": from_file,
    "segments": from_segments,
}


def prepare_task_spec(task_source: str, ctx: TaskContext) -> TaskSpec:
    """Build the run's tasks and check the batch: ``n_evals`` tasks, one seed
    each, one member env each."""
    if task_source not in TASK_SOURCES:
        raise ValueError(f"Unknown task_source '{task_source}'. Choose from: {list(TASK_SOURCES)}")
    if not (ctx.n_evals == len(ctx.eval_seed) == ctx.env.num_envs):
        raise ValueError(
            f"n_evals={ctx.n_evals}, {len(ctx.eval_seed)} seeds, and {ctx.env.num_envs} envs "
            "must match"
        )
    spec = TASK_SOURCES[task_source](ctx)
    if len(spec) != ctx.n_evals:
        raise ValueError(
            f"task_source='{task_source}' gave {len(spec)} tasks; n_evals={ctx.n_evals}"
        )
    return spec

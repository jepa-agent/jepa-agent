"""The episode: the driver's ledger, the execution verb, and the loop.

Time scales and units (docs/design/agents.md, "Time scales"):

- **env step** — one raw simulator step, consuming one **env action**.
- **frameskip action (fs action)** — ``frameskip`` consecutive env actions
  flattened into one vector (``action_dim = env_action_dim * frameskip``),
  normalized; the agent's atomic action, one predictor step. (Not Atari-style
  action repeat: the env actions are distinct, not one action held for
  ``frameskip`` frames.)
- **replan** — the decision *event* between executed blocks: at each replan a
  planner imagines ``horizon_fs_actions`` ahead and the agent executes only
  the first ``n_taken_fs_actions``. ``replan_idx`` / ``num_replans`` /
  ``budget_replans`` index and count these events.

Units live in the names: scalar counts carry a unit tag — ``*_fs_actions``
counts frameskip actions, ``*_env_steps`` counts env steps (1 fs action =
``frameskip`` env steps) — and conversions divide exactly or raise, never
silently floor. Tensors keep plain names (``actions``, ``executed``) and are
always frameskip actions; bare ``frameskip`` is always the integer ratio.
Each side speaks its native currency — the model side normalized fs actions,
the env raw env actions — and the
:class:`~jepa_agent.agents.action_space.ActionSpaceSpec` is the single converter,
applied inside :meth:`BatchEpisode.step`.

Three verbs for three things: the agent *acts* on the batch's live episodes
(:attr:`BatchEpisode.active` — finished episodes are never planned for), the
episode *steps* (scatters the live episodes' actions into a full block whose
finished rows hold the env no-op, converts currency, steps the
goal-conditioned env in lockstep, records — one atomic call that returns the
:class:`~jepa_agent.envs.core.Feedback` transition record for the live episodes),
and the agent *adapts* from that record. :func:`run_episode` alternates them. The loop has
no state of its own — state lives in the :class:`BatchEpisode` (the ledger and
the tasks), the agent (its verbs' internals), and the env (the sim) — so the
driver is a module-level function.
"""

import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.envs.core import Feedback, ObsDict
from jepa_agent.envs.vector import VectorAgentEnv

if TYPE_CHECKING:
    from jepa_agent.agents.base import BaseAgent, Goal


class SuccessCheck(StrEnum):
    """Which states of an executed block the env's ``success`` verdict counts
    at — the evaluation protocol's notion of "reached".

    ``BLOCK_END`` counts only the state after the whole block (the DINO-WM
    protocol: the planned actions run, then the state they end in is judged),
    so a block that crosses the goal region and leaves it again has not
    succeeded. ``EVERY_ENV_STEP`` counts every env step of the block, so the
    first crossing succeeds even mid-frameskip and the reach step is exact.
    The env's ``evaluate`` runs on every state either way: the per-step
    metrics and the verdicts handed to the agent are unaffected.
    """

    BLOCK_END = "block_end"
    EVERY_ENV_STEP = "every_env_step"


class BatchEpisode:
    """The episode in progress: a reset env, one task per episode, the
    action-space spec, a replan budget, and the ledger of what ran and what was
    observed.

    ``step`` is the only way to advance the env, and it always records —
    finished rows are masked to the env no-op inside it, so no caller can
    forget either. Everything model-facing here is data the agent produced or
    already saw; the eval bookkeeping (``done``, ``fs_actions_to_success``,
    ``logs``) is off-limits to agents by convention. Buffers are preallocated
    to the budget and cursor-written per replan — the episode is
    cadence-agnostic: each ``step`` appends whatever block length actually
    ran. Obs retention is at the fs stride; env-stride history is transient in
    the returned :class:`~jepa_agent.envs.core.Feedback`.

    The episode is the seam between privileged state and the agent: it holds
    the tasks, reads the env's states, scores them with the env's own
    ``evaluate(state, task)``, and hands the agent only frames and verdicts.
    Which of a block's verdicts count as a reach is the protocol's
    ``success_check`` (:class:`SuccessCheck`; the block end by default).
    """

    def __init__(
        self,
        env: VectorAgentEnv,
        obs_0: ObsDict,
        action_spec: ActionSpaceSpec,
        *,
        tasks: Sequence[Any] | np.ndarray,
        budget_replans: int,
        n_taken_fs_actions: int,
        keep_env_stride_frames: bool = False,
        success_check: SuccessCheck = SuccessCheck.BLOCK_END,
    ) -> None:
        batch = next(iter(obs_0.values())).shape[0]
        if len(tasks) != batch:
            raise ValueError(f"{len(tasks)} tasks for a batch of {batch} episodes")
        self.env = env
        self.action_spec = action_spec
        self.success_check = SuccessCheck(success_check)
        """Where in a block success counts: its end state (DINO-WM) or every env step."""
        self.tasks = tasks
        """One task per episode — what the env judges each state against (a
        goal state for the envs here). Privileged: never handed to the agent."""
        self.budget_replans = budget_replans
        """Replans this episode may execute (the caller's evaluation budget)."""
        self.budget_fs_actions = budget_replans * n_taken_fs_actions
        """Ledger size: ``budget_replans * n_taken_fs_actions`` frameskip actions."""
        self.budget_env_steps = self.budget_fs_actions * action_spec.frameskip
        self.actions = torch.zeros(batch, self.budget_fs_actions, action_spec.action_dim)
        self.obs: ObsDict = {
            key: np.zeros((batch, self.budget_fs_actions + 1, *val.shape[2:]), dtype=val.dtype)
            for key, val in obs_0.items()
        }
        """Frameskip-stride observation buffer, ``(B, budget + 1, ...)`` per
        key: frame ``t`` is the observation after ``t`` executed frameskip
        actions (frame 0 is ``obs_0``)."""
        for key, val in obs_0.items():
            self.obs[key][:, :1] = val
        self.frames: ObsDict | None = None
        """Env-stride frames, ``(B, budget_env_steps + 1, ...)`` per key, kept
        only on request (``keep_env_stride_frames``) for videos and latent dumps;
        the ledger the agent reads is :attr:`obs`, at the fs stride."""
        if keep_env_stride_frames:
            self.frames = {
                key: np.zeros((batch, self.budget_env_steps + 1, *val.shape[2:]), dtype=val.dtype)
                for key, val in obs_0.items()
            }
            for key, val in obs_0.items():
                self.frames[key][:, :1] = val
        self.metrics: dict[str, np.ndarray] = {}
        """Per-env-step diagnostics from the env's ``evaluate`` (everything but
        ``success``), ``(B, budget_env_steps)`` per metric; allocated at the
        first block, when the env's metric names are known."""
        self.done = np.zeros(batch, dtype=bool)
        """(B,) STICKY success: the episode ORs the verdicts ``success_check``
        counts, so momentum drift after first reach never un-succeeds."""
        self.fs_actions_to_success = np.full(batch, np.inf)
        """(B,) frameskip actions until first success, ``np.inf`` where not
        reached — derived here from the done flips, not an env concern.
        Attributed to the end of the block containing the reach, like legacy
        ``action_len``, so protocol curves stay comparable."""
        self.env_steps_to_success = np.full(batch, np.inf)
        """(B,) exact env steps until the first counted success state,
        ``np.inf`` where not reached — the reach step at full resolution
        (plots stop here; under ``BLOCK_END`` always a block end);
        ``fs_actions_to_success`` is its block-attributed counterpart."""
        self.success_any_env_step = np.zeros(batch, dtype=bool)
        """(B,) STICKY: some executed env step met the env's success verdict,
        whatever ``success_check`` counts. Under ``BLOCK_END`` this is the
        ``EVERY_ENV_STEP`` verdict of the executed trajectory (an episode
        runs on until a block ends in success, so nothing is cut short); a
        separate ``EVERY_ENV_STEP`` run replans differently and can differ.
        Under ``EVERY_ENV_STEP`` it equals :attr:`done`."""
        self.env_steps_to_success_any_env_step = np.full(batch, np.inf)
        """(B,) env steps until the first success verdict at any env step,
        ``np.inf`` where there was none; never above
        :attr:`env_steps_to_success`."""
        self.num_replans = 0
        """Replans executed so far."""
        self.logs: list[dict[str, Any]] = []
        """One dict per executed replan (planning/adaptation metrics)."""
        self._cursor = 0

    @property
    def replans_left(self) -> bool:
        """Whether the replan budget allows another ``step``."""
        return self.num_replans < self.budget_replans

    @property
    def batch_size(self) -> int:
        return self.done.shape[0]

    @property
    def episode_idx(self) -> np.ndarray:
        """(B,) every episode index — the full-batch view of the ledger."""
        return np.arange(self.batch_size)

    @property
    def any_active(self) -> bool:
        return not self.done.all()

    @property
    def active(self) -> "EpisodeView":
        """The live episodes (``~done``) as the agent should see them: planning
        only these is where the batched loop saves its compute."""
        return EpisodeView(self, np.flatnonzero(~self.done))

    @property
    def view(self) -> "EpisodeView":
        """Every episode as the agent's read surface (the full-batch view)."""
        return EpisodeView(self, self.episode_idx)

    @property
    def num_fs_actions(self) -> int:
        """Total frameskip actions executed so far."""
        return self._cursor

    @property
    def num_env_steps(self) -> int:
        """Total env steps executed so far (``num_fs_actions * frameskip``)."""
        return self._cursor * self.action_spec.frameskip

    @property
    def env_frames(self) -> ObsDict:
        """(B, num_env_steps + 1, ...) per key: every simulator frame of the
        episode. Only available when constructed with ``keep_env_stride_frames``."""
        if self.frames is None:
            raise RuntimeError(
                "env-stride frames were not kept; construct the episode with "
                "keep_env_stride_frames=True"
            )
        return {key: val[:, : self.num_env_steps + 1] for key, val in self.frames.items()}

    @property
    def executed(self) -> torch.Tensor:
        """(B, num_fs_actions, action_dim) view of the executed action prefix."""
        return self.actions[:, : self._cursor]

    @property
    def observed(self) -> ObsDict:
        """(B, num_fs_actions + 1, ...) per key: frames observed so far, at the
        frameskip stride — history-conditioned agents read this."""
        return {key: val[:, : self._cursor + 1] for key, val in self.obs.items()}

    @property
    def last_obs(self) -> ObsDict:
        """(B, 1, ...) per key: the most recent env observation."""
        return {key: val[:, self._cursor : self._cursor + 1] for key, val in self.obs.items()}

    def step(self, actions: torch.Tensor, episode_idx: np.ndarray | None = None) -> Feedback:
        """Execute one replan: ``actions`` are ``(len(episode_idx), n, action_dim)``
        frameskip actions for the episodes ``episode_idx`` (default: the live
        ones, as :attr:`active` exposes them).

        The live episodes' actions are scattered into a full ``(B, n, action_dim)``
        block whose other rows — finished episodes, and any done one among
        ``episode_idx`` — hold the env no-op, so the batch steps in lockstep
        and a finished episode can never receive a planned action. The block
        is converted to env currency, stepped, scored with the env's
        ``evaluate`` at EVERY state of the block, and recorded before anyone
        else sees it (``done`` counts the verdicts ``success_check`` selects).
        Returns the transition record for the episodes that actually ran a
        plan: their ``executed`` actions and the env's response — its
        ``success`` is the env's verdict at every env step, as evaluated —
        with ``feedback.episode_idx`` naming them.
        """
        idx = np.flatnonzero(~self.done) if episode_idx is None else np.asarray(episode_idx)
        if actions.shape[0] != len(idx):
            raise ValueError(
                f"actions cover {actions.shape[0]} episodes but {len(idx)} were addressed"
            )
        live = ~self.done[idx]  # done episodes among the addressed ones fall back to the no-op
        idx = idx[live]
        actions = actions.detach()[torch.as_tensor(live)]
        num_taken = actions.shape[1]
        full = (
            self.action_spec.fs_noop.to(actions.dtype)
            .expand(self.batch_size, num_taken, -1)
            .clone()
        )
        full[torch.as_tensor(idx)] = actions.to(full.device)
        obses, states = self.env.step(self.action_spec.to_env(full))
        verdicts = self.env.evaluate(states, self.tasks)  # {"success": (B, T), <metric>: (B, T)}
        success = np.asarray(verdicts["success"], dtype=bool)
        # the acted-on frame in front: env-stride T + 1 frames per row
        obs = {
            key: np.concatenate([self.last_obs[key], np.asarray(val)], axis=1)
            for key, val in obses.items()
        }
        self._record(full, obs, verdicts)
        return Feedback(
            obs={key: val[idx] for key, val in obs.items()},
            success=success[idx],
            executed=actions,
            episode_idx=idx,
        )

    def log(self, entry: dict[str, Any] | None) -> None:
        """Append one replan's metrics, stamped with the replan index."""
        self.logs.append({"replan": self.num_replans, **(entry or {})})

    def _record(
        self, executed: torch.Tensor, obs: ObsDict, verdicts: dict[str, np.ndarray]
    ) -> None:
        """Append one full executed block (all rows): actions, frames at both
        strides, per-step metrics, and the done / success bookkeeping from the
        full-batch verdicts."""
        num_taken = executed.shape[1]
        num_env = num_taken * self.action_spec.frameskip
        env_cursor = self.num_env_steps
        self.actions[:, self._cursor : self._cursor + num_taken] = executed
        for key, buf in self.obs.items():
            # env-stride segment -> frameskip stride; frame 0 repeats buf[cursor]
            buf[:, self._cursor + 1 : self._cursor + 1 + num_taken] = obs[key][
                :, self.action_spec.frameskip :: self.action_spec.frameskip
            ]
        if self.frames is not None:
            for key, buf in self.frames.items():
                buf[:, env_cursor + 1 : env_cursor + 1 + num_env] = obs[key][:, 1:]
        for key, values in verdicts.items():
            if key == "success":
                continue
            if key not in self.metrics:
                self.metrics[key] = np.full((self.batch_size, self.budget_env_steps), np.nan)
            self.metrics[key][:, env_cursor : env_cursor + num_env] = values
        success = np.asarray(verdicts["success"], dtype=bool)  # (B, num_env) per env step
        # every verdict, before the protocol masks any. Sticky, and a done row
        # is already set (its reach was an env step), so the no-op steps after
        # an episode's end never move the reach step
        any_step = success.any(axis=1) & ~self.success_any_env_step
        self.env_steps_to_success_any_env_step[any_step] = (
            env_cursor + success.argmax(axis=1)[any_step] + 1
        )
        self.success_any_env_step |= any_step
        if self.success_check is SuccessCheck.BLOCK_END:
            # only the block's end state counts: mask the interior verdicts
            success = success & (np.arange(num_env) == num_env - 1)
        reached = success.any(axis=1)
        newly_done = reached & ~self.done
        first_reach = success.argmax(axis=1)  # index of the first True, valid where reached
        self.env_steps_to_success[newly_done] = (
            self._cursor * self.action_spec.frameskip + first_reach[newly_done] + 1
        )
        self.fs_actions_to_success[newly_done] = self._cursor + num_taken
        self.done |= reached
        self._cursor += num_taken
        self.num_replans += 1


class EpisodeView:
    """The agent's read surface: a subset of a :class:`BatchEpisode`'s episodes
    (the live ones at one replan, or all of them) with the same history views
    as the episode, restricted to ``episode_idx``. Finished episodes are simply
    absent, so a planner's batch shrinks as episodes succeed (done is sticky,
    so the set only ever shrinks)."""

    def __init__(self, episode: BatchEpisode, episode_idx: np.ndarray) -> None:
        self._episode = episode
        self.episode_idx = np.asarray(episode_idx)
        """(B_live,) indices into the episode's batch."""

    @property
    def action_spec(self) -> ActionSpaceSpec:
        return self._episode.action_spec

    @property
    def batch_size(self) -> int:
        """The FULL episode batch (``episode_idx`` indexes into it)."""
        return self._episode.batch_size

    @property
    def num_fs_actions(self) -> int:
        return self._episode.num_fs_actions

    @property
    def executed(self) -> torch.Tensor:
        """(B_live, num_fs_actions, action_dim)."""
        return self._episode.executed[torch.as_tensor(self.episode_idx)]

    @property
    def observed(self) -> ObsDict:
        """(B_live, num_fs_actions + 1, ...) per key."""
        return {key: val[self.episode_idx] for key, val in self._episode.observed.items()}

    @property
    def last_obs(self) -> ObsDict:
        """(B_live, 1, ...) per key."""
        return {key: val[self.episode_idx] for key, val in self._episode.last_obs.items()}


def run_episode(
    agent: "BaseAgent",
    env: VectorAgentEnv,
    obs_0: ObsDict,
    goal: "Goal | None",
    action_spec: ActionSpaceSpec,
    *,
    tasks: Sequence[Any] | np.ndarray,
    max_replans: int | None = None,
    max_env_steps: int | None = None,
    keep_env_stride_frames: bool = False,
    success_check: SuccessCheck = SuccessCheck.BLOCK_END,
    on_replan: Callable[[BatchEpisode], None] | None = None,
) -> BatchEpisode:
    """Drive a batch of goal-reaching episodes: reset, then alternate
    act -> step -> adapt until every episode has succeeded, the agent stops
    itself, or the budget runs out.

    The env must already be reset to the initial states by the caller;
    ``tasks`` are what the env judges each episode against (``goal`` is the
    agent's view of the same target, or ``None`` for an agent that needs no
    target; each side may be given nothing). The budget is the caller's (an
    evaluation-protocol fact, not an agent property), given as ``max_replans``
    and/or ``max_env_steps``
    (= ``max_replans * n_taken_fs_actions * frameskip``). ``max_env_steps``
    must be a whole number of replans; providing both is a consistency check
    and they must agree exactly. ``success_check`` is the protocol's notion
    of reached — the state each executed block ends in (the DINO-WM default)
    or any env step of it. ``keep_env_stride_frames`` retains every
    simulator frame for videos and latent dumps. ``on_replan`` is called with
    the episode after every executed replan has been logged, so a caller can
    report progress while the episode runs. Returns the final episode; the
    evaluation layer summarizes it (:mod:`jepa_agent.planning.report`).
    """
    env_steps_per_replan = agent.n_taken_fs_actions * action_spec.frameskip
    if max_env_steps is not None:
        if max_env_steps % env_steps_per_replan:
            raise ValueError(
                f"max_env_steps={max_env_steps} is not a whole number of replans "
                f"(1 replan = n_taken_fs_actions * frameskip = {env_steps_per_replan} env steps)"
            )
        implied = max_env_steps // env_steps_per_replan
        if max_replans is None:
            max_replans = implied
        elif max_replans != implied:
            raise ValueError(
                f"max_replans={max_replans} and max_env_steps={max_env_steps} disagree: "
                f"max_env_steps implies {implied} replans at {env_steps_per_replan} env steps each"
            )
    if max_replans is None:
        raise ValueError("provide a budget: max_replans or max_env_steps")
    agent.reset(goal)
    episode = BatchEpisode(
        env,
        obs_0,
        action_spec,
        tasks=tasks,
        budget_replans=max_replans,
        n_taken_fs_actions=agent.n_taken_fs_actions,
        keep_env_stride_frames=keep_env_stride_frames,
        success_check=success_check,
    )
    while episode.replans_left and episode.any_active and not agent.should_stop():
        view = episode.active
        t0 = time.perf_counter()
        actions = agent.act(view)
        t_act = time.perf_counter() - t0
        feedback = episode.step(actions, episode_idx=view.episode_idx)
        # timing diagnostics ride along with the adaptation logs: how long the
        # decision took and how many episodes were live (= planned for)
        n_active = len(view.episode_idx)
        episode.log({"t_act_s": t_act, "n_active": n_active, **(agent.adapt(feedback) or {})})
        if on_replan is not None:
            on_replan(episode)
    return episode

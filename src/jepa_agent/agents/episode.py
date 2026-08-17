"""The episode: explicit loop state, and the driver that alternates the verbs.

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
  ``max_replans`` index and count these events.

Units live in the names: scalar counts carry a unit tag — ``*_fs_actions``
counts frameskip actions, ``*_env_steps`` counts env steps (1 fs action =
``frameskip`` env steps) — and conversions divide exactly or raise, never
silently floor. Tensors keep plain names (``actions``, ``executed``) and are
always frameskip actions; bare ``frameskip`` is always the integer ratio.

And three verbs for three things: the world model *imagines* (``wm.rollout``,
inside ``act``), the executor *executes* one action chunk, and
:func:`run_episode` alternates them. The loop has no state of its own — state
lives in the :class:`BatchEpisode` (what the agent produced and already saw),
the agent (its verbs' internals), and the executor (everything privileged) —
so the driver is a module-level function, not a method on any class.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from jepa_agent.envs.core import ObsDict

if TYPE_CHECKING:
    from jepa_agent.agents.base import BaseAgent, Goal
    from jepa_agent.agents.executor import Executor


@dataclass
class Feedback:
    """Execution result for one replan — transient, consumed by ``adapt``."""

    obs: ObsDict
    """Env-stride observation segment for the executed actions:
    ``n_taken_fs_actions * frameskip + 1`` frames per key, including the frame
    the agent acted on. In stochastic envs a replay-based executor's early
    frames may differ across replans."""

    actions: torch.Tensor
    """(B, n_taken_fs_actions, action_dim) frameskip actions actually executed —
    the agent's proposal with already-done rows overwritten so the env runs its
    no-op (the env-space ZERO action). Recorded in normalized space like
    every action, so the stored value is ``normalize(0_env) = -mean/std`` —
    not the normalized-space zero tensor. Anything else would break replay:
    ``denormalize(episode.executed)`` must equal exactly what the env ran."""

    done: np.ndarray
    """(B,) bool — episodes finished (success), cumulative; computed inside
    the executor."""

    replan_idx: int
    """0-based index of this replan within the episode."""


class BatchEpisode:
    """The loop's state, agent-visible: executed actions and observed frames
    at the frameskip stride, plus done flags.

    Everything here is data the agent produced or already saw — the privilege
    boundary is unchanged. Both buffers are preallocated and index-written per
    replan: actions at ``(B, max_replans * n_taken_fs_actions, action_dim)``,
    observations at ``(B, max_replans * n_taken_fs_actions + 1, ...)`` per key
    (frame ``t`` is the observation after ``t`` executed frameskip actions;
    frame 0 is ``obs_0``). :attr:`executed`, :attr:`observed`, and
    :attr:`last_obs` hand out views. Env-stride history stays executor-side.
    """

    def __init__(
        self,
        obs_0: ObsDict,
        *,
        max_replans: int,
        n_taken_fs_actions: int,
        action_dim: int,
        frameskip: int,
    ) -> None:
        batch = next(iter(obs_0.values())).shape[0]
        #: frameskip actions executed per replan
        self.n_taken_fs_actions = n_taken_fs_actions
        #: env steps per frameskip action (subsamples env-stride feedback obs)
        self.frameskip = frameskip
        self.actions = torch.zeros(batch, max_replans * n_taken_fs_actions, action_dim)
        total_fs_actions = max_replans * n_taken_fs_actions
        self.obs: ObsDict = {
            key: np.zeros((batch, total_fs_actions + 1, *val.shape[2:]), dtype=val.dtype)
            for key, val in obs_0.items()
        }
        """Frameskip-stride observation buffer, ``(B, total_fs_actions + 1, ...)``
        per key: frame ``t`` is the observation after ``t`` executed frameskip
        actions (frame 0 is ``obs_0``)."""
        for key, val in obs_0.items():
            self.obs[key][:, :1] = val
        self.done = np.zeros(batch, dtype=bool)
        self.fs_actions_to_success = np.full(batch, np.inf)
        """(B,) frameskip actions until first success, ``np.inf`` where not
        reached — derived here from the done flips, not an executor concern.
        Env steps to success = ``fs_actions_to_success * frameskip``."""
        self.num_replans = 0
        """Replans executed so far."""
        self.logs: list[dict[str, Any]] = []
        """One dict per executed replan (planning/adaptation metrics)."""

    @property
    def num_fs_actions(self) -> int:
        """Total frameskip actions executed so far (= ``num_replans * n_taken_fs_actions``)."""
        return self.num_replans * self.n_taken_fs_actions

    @property
    def executed(self) -> torch.Tensor:
        """(B, num_fs_actions, action_dim) view of the executed action prefix."""
        return self.actions[:, : self.num_fs_actions]

    @property
    def observed(self) -> ObsDict:
        """(B, num_fs_actions + 1, ...) per key: frames observed so far, at the
        frameskip stride — history-conditioned agents read this."""
        return {key: val[:, : self.num_fs_actions + 1] for key, val in self.obs.items()}

    @property
    def last_obs(self) -> ObsDict:
        """(B, 1, ...) per key: the most recent env observation."""
        end = self.num_fs_actions
        return {key: val[:, end : end + 1] for key, val in self.obs.items()}

    def record(self, feedback: Feedback) -> None:
        """Append one executed block: write the action and observation buffers,
        update the done / fs_actions_to_success bookkeeping."""
        start = self.num_fs_actions
        self.actions[:, start : start + self.n_taken_fs_actions] = feedback.actions
        for key, buf in self.obs.items():
            # env-stride segment -> frameskip stride; frame 0 repeats buf[start]
            buf[:, start + 1 : start + 1 + self.n_taken_fs_actions] = np.asarray(feedback.obs[key])[
                :, self.frameskip :: self.frameskip
            ]
        newly_done = feedback.done & ~self.done
        self.fs_actions_to_success[newly_done] = start + self.n_taken_fs_actions
        self.done = feedback.done.copy()
        self.num_replans += 1


def run_episode(
    agent: "BaseAgent",
    executor: "Executor",
    obs_0: ObsDict,
    goal: "Goal",
    *,
    max_replans: int | None = None,
    max_env_steps: int | None = None,
) -> BatchEpisode:
    """Drive a batch of goal-reaching episodes: reset, then alternate
    act -> execute -> adapt until the executor reports all episodes done, the
    agent stops itself, or the budget runs out.

    The budget is the caller's (an evaluation-protocol fact, not an agent
    property), given as ``max_replans`` and/or ``max_env_steps``
    (= ``max_replans * n_taken_fs_actions * frameskip``). ``max_env_steps``
    must be a whole number of replans; providing both is a consistency check
    and they must agree exactly. Returns the final episode; the evaluation
    layer summarizes it.
    """
    env_steps_per_replan = agent.n_taken_fs_actions * executor.frameskip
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
        obs_0,
        max_replans=max_replans,
        n_taken_fs_actions=agent.n_taken_fs_actions,
        action_dim=executor.action_dim,
        frameskip=executor.frameskip,
    )
    while episode.num_replans < max_replans and not executor.finished() and not agent.should_stop():
        actions = agent.act(episode)
        feedback = executor.execute(episode, actions)
        episode.record(feedback)
        adapt_logs = agent.adapt(actions, feedback)
        episode.logs.append({"replan": episode.num_replans, **(adapt_logs or {})})
    return episode

# Agent design

An agent chooses actions toward a goal and can learn from what those actions
did. In jepa-agent the usual agent plans with a world model by receding-horizon
model-predictive control (MPC). It imagines action sequences in latent space,
executes the first few actions of the best one in the simulator, and plans
again from the new frame. Test-time adaptation adds one step to each replan, in
which the agent updates its world model from the transitions it just saw.

This page is for anyone who runs or changes a planning evaluation.
[envs.md](envs.md) covers the environment side, and
[world-model.md](world-model.md) covers the model the planner uses.

## Episode loop

An episode alternates three steps until every goal is reached or the budget
runs out.

```python
# run_episode in jepa_agent/agents/episode.py, without logging and timing
agent.reset(goal)
while episode.replans_left and episode.any_active and not agent.should_stop():
    view = episode.active               # the episodes still running
    actions = agent.act(view)           # choose the next block of actions
    feedback = episode.step(actions, episode_idx=view.episode_idx)
    agent.adapt(feedback)               # learn from that block, if the agent adapts
```

1. The agent looks at what it has observed and chooses the next block of
   actions.
2. The episode executes that block in the env, scores the resulting states
   against the goal and records everything.
3. The agent learns from the block it just ran, if it has an adaptation
   method.

The loop itself, `run_episode`, is a plain function with no state of its own.
The agent owns every decision about cadence and learning. The episode owns the
record of what happened, and it is the only way to advance the env, so nothing
can run without being recorded.

Episodes run as a batch, and the loop stops early once every episode in the
batch has succeeded. The budget is a number of replans, `max_replans` in the
plan config. With `max_replans: 1` the run is open-loop, one plan executed
without replanning.

## Planning evaluations

You run a planning evaluation through a project's `plan.py`, which composes a
plan config and calls the shared runner. The AdaJEPA project shows the common
cases.

```bash
# AdaJEPA arm on pre-sampled segments (paper protocol; agent=adajepa is the config default)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval \
    ckpt_path=... segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl

# frozen baseline, batched (agent.adapt.lr=0 agent.adapt.steps=0 keeps the per-sample protocol)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval agent=planner \
    ckpt_path=... segments_path=...
```

Three config groups choose what runs.

- `agent=planner|adajepa` picks a frozen planner or one with test-time
  adaptation.
- `planner=gd|cem|mppi` picks the optimizer.
- `objective=last|all|staged` picks what the planner scores against the goal.

MPPI plans only with a TD-MPC2 model, and test-time adaptation needs a JEPA
world model with its training objective.

### Plan settings

These are the settings you change most often.

| Key | Default | Meaning |
|---|---|---|
| `agent.n_taken_env_steps` | 5 | env steps executed per replan; null executes the full planned horizon |
| `max_replans` | 20 | replan budget per episode; 1 is open-loop |
| `success_check` | `block_end` | `block_end` (DINO-WM) or `every_env_step` |
| `task_source` | `dset` | where tasks come from: `dset`, `dset_final`, `random_action`, `random_state`, `file`, `segments` or `pointmaze_recorded` |
| `n_evals` | 50 | number of evaluation episodes |
| `raw_action_low`, `raw_action_high` | null | action bounds in raw env units |
| `agent.adapt.*` | | the adaptation settings of `agent=adajepa` |

The planner's own horizon is `planner.horizon_env_steps`, where null means the
task's `goal_H`.

## Goal visibility

The agent sees the goal only as an observation, usually the goal frame. It
never sees the goal state, the simulator state or any metric. The episode keeps
the true states and the task, the env judges success against them, and the
agent receives the frames and the per-step success flags.

This split is what makes a planning result mean something. A world model that
plans from pixels cannot read the answer from privileged state. Because the env
judges success against the same task that produced the goal frame, the verdict
cannot disagree with the goal the agent was shown. Metrics and videos are read
from the episode's record after the run, so they describe the exact trajectory
that produced the success flags.

## Success timing

By default, success is judged on the state at the end of each replan block,
which spans several env steps. This is the DINO-WM protocol, so results stay
comparable with the papers. A trajectory that crosses the goal in the middle of
a block and leaves it again does not count.

Set `success_check: every_env_step` to count the first env step that reaches
the goal instead. Either way, success is sticky, so an episode that has
succeeded stays done.

```python
# BatchEpisode._record in jepa_agent/agents/episode.py, the success bookkeeping of one block
success = np.asarray(verdicts["success"], dtype=bool)  # (B, num_env): the verdict at every env step
any_step = success.any(axis=1) & ~self.success_any_env_step
self.success_any_env_step |= any_step  # final_eval/success_rate_any_env_step
if self.success_check is SuccessCheck.BLOCK_END:
    success = success & (np.arange(num_env) == num_env - 1)  # only the block's last state counts
reached = success.any(axis=1)
self.done |= reached  # sticky; final_eval/success_rate
```

A run reports both readings. `final_eval/success_rate` follows
`success_check`, and `final_eval/success_rate_any_env_step` counts an episode
whose state met the goal at any executed env step. Under `block_end` the second
number is the `every_env_step` verdict on the trajectories this run executed. A
separate `every_env_step` run can still differ from it, because it stops at
other steps, which changes later planning and adaptation. An env step here is a
state the env wrapper returns, after any action repeat inside the wrapper (DMC,
OGBench, ManiSkill), so a success between those repeats is not seen.

Each run also writes `episodes.npz` (`save_episodes: true` by default). It
holds every episode's executed actions, in model units and in raw env units,
and both success verdicts with their first-reach steps, one row per task in
`task_spec.npz`. With the task spec's start states it is enough to replay a run
in the simulator, for a video or another success rule, without planning again.

Plots and videos stop at the step where success was counted. Reported metrics
are read at the end of the block in which the episode succeeded, so under
`every_env_step` they can include some drift after the first success.

## Batched episodes

All episodes in a batch advance together, one block per replan. When an
episode succeeds, it stops being planned for, and the env executes a no-op for
it so the batch keeps one shape. Planning cost therefore grows with the number
of episodes still running.
[active_set_planning.md](../../projects/planning_optimization/active_set_planning.md)
measures the saving.

```python
# BatchEpisode.step in jepa_agent/agents/episode.py, without checks and dtype or device moves
full = self.action_spec.fs_noop.expand(self.batch_size, num_taken, -1).clone()  # no-op rows
full[torch.as_tensor(idx)] = actions  # the episodes still running get their planned actions
obses, states = self.env.step(self.action_spec.to_env(full))  # the batch steps in lockstep
```

A shrinking batch gives equivalent results, but not always bit for bit. GPU
kernels choose algorithms by tensor shape, so a row planned among 50 rows and
among 6 can differ at float-noise level. Over 100 gradient steps that
difference can grow into a different, equally good plan. Per-sample runs with a
batch of one are not affected.

The AdaJEPA paper protocol, `agent=adajepa`, runs each task as its own batch
of one, so each trajectory adapts its own copy of the original weights.

## Time units

Two time units appear throughout the configs and logs.

- An **env step** is one simulator tick with one raw env action.
- A **frameskip action** is `frameskip` consecutive env steps, flattened into
  one normalized vector. It is the world model's atomic step. Unlike action
  repeat, the env actions inside it can all differ.

Names that end in `_env_steps` count env steps, and names that end in
`_fs_actions` count frameskip actions. A config value in env steps must divide
evenly by `frameskip`, or the run stops with an error. The model works in
normalized frameskip actions and the env in raw env actions, and
`ActionSpaceSpec` converts between them.

## Planner agent

`agent=planner` and `agent=adajepa` run the same agent class, `PlannerAgent`.
By default the planner conditions on the current frame alone. With
`reuse_actions: true`, the default, each replan starts from the unexecuted tail
of the previous plan.

```text
# sketch of PlannerAgent.act in jepa_agent/agents/planning_agent.py
warm_start = memo[view.episode_idx] if an earlier replan left a memo else None
context = Context.from_view(view, n_context_fs_actions)  # 0 history actions: the current frame only
plan = planner.plan(context, goal, warm_start=warm_start, step=replan_idx)  # horizon_fs_actions long
if reuse_actions:
    memo[view.episode_idx] = plan[:, n_taken_fs_actions:]  # the unexecuted tail
replan_idx += 1
return plan[:, :n_taken_fs_actions]  # the block the episode executes
```

A frozen MPC baseline and AdaJEPA differ only in the adaptation passed to the
agent, so the experiment arm is a config choice, not a different code path.
The planner is a plain optimizer. It runs its optimization steps (`opt_steps`,
100 for GD) entirely in imagination and never touches the simulator.

### Action bounds

The GD and CEM planners propose unbounded actions by default, which matches
the reference implementations. MPPI always clamps to the model's action bound.
To bound proposals, set `raw_action_low` and `raw_action_high` to vectors of
length `env_action_dim` in raw env units, with low strictly below high in every
dimension. The bounds apply to GD, CEM and MPPI alike. The dataset's own action
range is never applied implicitly.
[TBD #2](../tbd.md#2-planners-default-to-unbounded-actions-planningplannersgdpy-cempy)
records the decision to keep the unbounded default.

## Test-time adaptation

An adaptation method runs after each executed block. It sees the frames that
came back, the actions that ran and the success flags, pooled over the
episodes still running. Finished episodes produce no transitions, so nothing
trains on their no-op steps.

AdaJEPA fine-tunes the world model on a small replay buffer of recent
transitions.

```text
# sketch of AdaJEPAAdaptation.on_feedback in jepa_agent/agents/adajepa.py
buffer.append((feedback.obs at the frameskip stride, feedback.executed))
trim the buffer per replay_buffer: the last N segments (recent<N>) or the N hardest (hard<N>)
if replans_so_far % finetune_every != 0:
    return
repeat steps times:  # one optimizer step each, on the parameters adaptation may change
    z = wm.encode(frames)  # the buffered segments as one sequence (kept apart under hard<N>)
    loss = mean over windows t of prediction_mse(wm.predict(z[:, t:t+H], a[:, t:t+H]), z[:, t+1:t+1+H])
    loss.backward(); optimizer.step()  # H = min(wm.num_hist, segment length)
return {"adajepa/pred_loss": the last step's loss}
```

Its settings live under `agent.adapt`, for example the learning rate, the
buffer and how often to adapt.

```yaml
adapt:
  lr: 5e-4
  steps: 1
  finetune_every: 1 # adapt every N replans
  replay_buffer: recent5 # false | 'recent<N>' | 'hard<N>'
  predictor_params: last_block # last transformer block + final norm (paper)
  encoder_params: last_child # last registered submodule = the head (paper)
```

`predictor_params` and `encoder_params` choose which parameters adaptation may
change. The options are `all`, `last_block`, `last_child`, `non_backbone` and
`projector`.

## New agents and adaptation methods

To write a new agent, subclass `BaseAgent` from `jepa_agent/agents/base.py`
and implement `act`. It receives a view of the episodes still running and
returns their next block of normalized frameskip actions.

```python
import torch

from jepa_agent.agents.base import BaseAgent


class RandomAgent(BaseAgent):
    def act(self, view):
        n = len(view.episode_idx)
        return torch.randn(n, self.n_taken_fs_actions, view.action_spec.action_dim)
```

A reactive agent reads `view.last_obs`, the latest frame. A history-conditioned
policy, such as a behavior-cloning transformer, reads the executed actions and
observed frames from the same view. The view never contains eval bookkeeping,
such as which episodes are done.

To write a new adaptation method, subclass `Adaptation` from
`jepa_agent/agents/adaptation.py`. `begin_episode` runs when new episodes
start, and is where you restore weights and clear buffers. `on_feedback`
receives each executed block and may return a dict of values to log. A
continual learner that never resets keeps its state in `begin_episode`.
Because the agent calls the adaptation, the same method works with every
planner.

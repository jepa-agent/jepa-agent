# Agent design

This page explains how an agent plans, acts and adapts during an evaluation
episode, for anyone who runs or changes a planning evaluation.
[envs.md](envs.md) covers the environment side, and
[world-model.md](world-model.md) covers the model the planner uses.

An agent chooses actions toward a goal and can learn from what those actions
did. In jepa-agent the usual agent plans with a world model. It imagines action
sequences in latent space, executes the first few actions of the best one in
the simulator, and plans again from the new frame. That is receding-horizon
model-predictive control (MPC). Test-time adaptation adds one more step to
each replan, in which the agent updates its world model from the transition it
just saw.

## Episode loop

An episode alternates three steps until every goal is reached or the budget
runs out.

1. The agent looks at what it has observed and chooses the next block of
   actions.
2. The episode executes that block in the env, scores the resulting states
   against the goal and records everything.
3. The agent learns from the block it just ran, if it has an adaptation
   method.

The loop itself is a plain function, `run_episode` in
`jepa_agent/agents/episode.py`, with no state of its own. The agent owns every
decision about cadence and learning. The episode object owns the record of
what happened, and it is the only way to advance the env, so nothing can run
without being recorded.

Episodes run as a batch, and the loop stops early once every episode in the
batch has succeeded. The budget is a whole number of replans, set with
`max_replans` in the plan config. With `max_replans: 1` the run is open-loop,
which means one plan executed without replanning.

## Planning evaluations

You run a planning evaluation through a project's `plan.py`, which composes a
plan config and calls the shared runner. The AdaJEPA project shows the common
cases.

```bash
# AdaJEPA arm on pre-sampled segments (paper protocol; agent=adajepa is the config default)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval \
    ckpt_path=... segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl

# frozen baseline under the identical protocol (batched)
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

These settings are the ones you change most often.

| Key | Meaning |
|---|---|
| `agent.n_taken_env_steps` | env steps executed per replan; null executes the full planned horizon |
| `max_replans` | replan budget per episode; 1 is open-loop |
| `success_check` | `block_end` (default, DINO-WM) or `every_env_step` |
| `task_source` | where tasks come from: `dset`, `dset_final`, `random_action`, `random_state`, `file` or `segments` |
| `n_evals` | number of evaluation episodes |
| `raw_action_low`, `raw_action_high` | optional action bounds in raw env units; null by default |
| `agent.adapt.*` | the adaptation settings of `agent=adajepa` |

The planner's own horizon is `planner.horizon_env_steps`, where null means the
task's `goal_H`.

## Goal visibility

The agent sees the goal only as an observation, usually the goal frame. It
never sees the goal state, the simulator state or any metric. The episode keeps
the true states and the task, and the env judges success against them. The agent
receives the frames and the per-step success flags.

This split is what makes a planning result mean something. A world model that
plans from pixels must not be able to read the answer from privileged state.
Because the env judges success against the same task that produced the goal
frame, the verdict cannot disagree with the goal the agent was shown.

The same rule keeps the record honest. Metrics and videos are read from the
episode's record after the run, and nothing is executed a second time. The
numbers therefore describe the exact trajectory that produced the success
flags.

## Success timing

By default, success is judged on the state at the end of each replan block,
which spans several env steps. This is the protocol DINO-WM uses, so results
stay comparable with the papers. Under it, a trajectory that crosses
the goal in the middle of a block and leaves it again does not count.

Set `success_check: every_env_step` to count the first env step that reaches
the goal instead. Either way, success is sticky, so an episode that has
succeeded stays done. A task that requires reaching the goal *and staying*
there would need a new success criterion in the env, but the loop would stay
the same.

A run reports both readings. `final_eval/success_rate` follows `success_check`,
and `final_eval/success_rate_any_env_step` counts an episode whose state met
the goal at any executed env step. Under `block_end` the second number is the
`every_env_step` verdict of the trajectories this run executed; under
`every_env_step` the two are equal. A separate `every_env_step` run can still
differ from it: that run replans at other steps, which shifts the planner's noise
for later samples of a per-sample run and, for AdaJEPA, the set of live episodes
it adapts on. An env step here is a state the env wrapper returns, after any
action repeat inside the wrapper (DMC, OGBench, ManiSkill), so a success between
those repeats is not seen.

Each run also writes `episodes.npz` (`save_episodes: true` by default): every
episode's executed actions, in model units and in raw env units, with both
success verdicts and their first-reach steps, one row per task in
`task_spec.npz`. With the task spec's start states it is enough to replay a run
in the simulator, for a video or another success rule, without planning again.

Plots and videos stop at the step where success was counted. Reported metrics
are read at the end of the block in which the episode succeeded. Under
`every_env_step` they can therefore include some drift after the first
success inside that block.

## Batched episodes

All episodes in a batch advance together, one block per replan. When an
episode succeeds, it stops being planned for, and the env executes a no-op for
it so the batch keeps one shape. Planning cost therefore grows with the number
of episodes still running, not with the batch size times the replan budget.
[active_set_planning.md](../../projects/planning_optimization/active_set_planning.md)
measures the saving.

Planning a shrinking batch gives the same results in meaning, but not always
bit for bit. GPU kernels choose algorithms by tensor shape, so a row planned
among 50 rows and among 6 can differ at float-noise level. Over 100 gradient
steps that difference can grow into a different, equally good plan.
Per-sample runs with a batch of one are not affected.

The AdaJEPA paper protocol, `agent=adajepa`, runs each task as its own batch
of one. Each trajectory then adapts its own copy of the weights, starting from
the original checkpoint.

## Time units

Two time units appear throughout the configs and logs.

- An **env step** is one simulator tick with one raw env action.
- A **frameskip action** is `frameskip` consecutive env steps, flattened into
  one normalized vector. It is the world model's atomic step. Unlike action
  repeat, the env actions inside it can all differ.

Names that end in `_env_steps` count env steps, and names that end in
`_fs_actions` count frameskip actions. A config value in env steps must divide
evenly by `frameskip`, or the run stops with an error. The planner imagines
its full horizon and the agent executes only the first part, as in standard
MPC.

The model works in normalized frameskip actions, and the env works in raw env
actions. `ActionSpaceSpec` in `jepa_agent/agents/action_space.py` converts
between them in one place.

## Planner agent

One agent class, `PlannerAgent` in `jepa_agent/agents/planning_agent.py`, runs
both `agent=planner` and `agent=adajepa`. At each replan it plans toward the
goal and returns the first actions of the plan. With `reuse_actions: true`,
the default, each replan starts from the unexecuted tail of the previous plan.

A frozen MPC baseline and AdaJEPA differ only in the adaptation passed to the
agent. The experiment arm is therefore a config choice, not a different code
path. By default the planner conditions on the current frame alone.

The planner itself is a plain optimizer. It holds the world model and the
objective, runs its optimization steps (`opt_steps`, 100 for GD) entirely in
imagination, and never touches the simulator. Only the chosen actions are
executed in the env.

### Action bounds

The GD and CEM planners propose actions without bounds by default, which
matches the reference implementations. MPPI always clamps to the model's
action bound. To bound them, set `raw_action_low` and
`raw_action_high` to vectors of length `env_action_dim` in raw env-action
units, with low strictly below high in every dimension. The bounds apply to
GD, CEM and MPPI proposals alike. The dataset's own action range is never
applied implicitly.
[TBD #2](../tbd.md#2-planners-default-to-unbounded-actions-planningplannersgdpy-cempy)
records the decision to keep the unbounded default.

## Test-time adaptation

An adaptation method runs after each executed block. It sees the frames that
came back, the actions that ran and the success flags, pooled over the
episodes still running. Episodes that have finished produce no transition, so
nothing trains on their no-op steps.

The AdaJEPA method in `jepa_agent/agents/adajepa.py` fine-tunes the world model
on a small replay buffer of recent transitions. You set it under
`agent.adapt`, for example the learning rate, the buffer (`recent5` or
`hard<N>`) and how often to adapt.

```yaml
adapt:
  lr: 5e-4
  steps: 1
  replay_buffer: recent5 # false | 'recent<N>' | 'hard<N>'
  predictor_params: last_block # last transformer block + final norm (paper)
  encoder_params: last_child # last registered submodule = the head (paper)
```

`predictor_params` and `encoder_params` choose which parameters adaptation may
change. The options are `all`, `last_block`, `last_child`, `non_backbone` and
`projector`. The choice lives in the experiment config, so the model
components need no adaptation logic of their own.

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
observed frames from the same view. The view never contains the eval
bookkeeping, such as which episodes are done.

To write a new adaptation method, subclass `Adaptation` from
`jepa_agent/agents/adaptation.py`. `begin_episode` runs when new episodes
start, and is where you restore weights and clear buffers. `on_feedback`
receives each executed block and may return a dict of values to log. A
continual learner that never resets is just a method whose `begin_episode`
keeps its state. Because the agent calls the adaptation, the same method works
with every planner.

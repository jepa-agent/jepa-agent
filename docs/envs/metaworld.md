# Meta-World (MT50)

Meta-World's 50 v3 manipulation tasks (Sawyer arm, MuJoCo ≥3.2) behind
`MetaworldAgentEnv`. All 50 share one observation layout, so a single
`MetaworldTask(task_name)` (`envs/metaworld/state.py`) covers them; the wrapper
(`envs/metaworld/wrapper.py`) composes the `metaworld.MT1` sim lazily and renders the
`corner` camera. Registry names are `metaworld_<slug>` (`drawer-open-v3` →
`metaworld_drawer_open`); the env config carries no task kwarg. MuJoCo + EGL in a
subprocess is fragile, so this env is `SyncVectorAgentEnv` only.

## Observation and state

Observation: `{"visual": (H, W, 3) uint8 corner render, "proprio": (4,) hand state}`.

State vector — chosen so `evaluate` is pure-numpy and sim-free, and so `restore`
reproduces the *recorded scene* (not merely the arm/object pose):

```
[ mw_obs (39) | native_success (1) | mocap_pos (3) | qpos (nq) | qvel (nv) | rand_vec (nr) ]
```

Ranges are recorded per collection in the collector manifest's `state_layout` (each split's sidecar `source_manifest`). Meta-World's 39-D
obs is uniform across tasks: end-effector at `obs[0:3]`, the first object at `obs[4:7]`,
the task goal at `obs[36:39]`. The eval-relevant head (obs + the native success flag) is
at fixed positions; everything after it is what `restore` needs:

- **`mocap_pos`** — `data.mocap_pos` of the `mocap` body, the arm's weld target. Actions
  are *increments* to it, so without restoring it the first action after a restore yanks
  the arm back toward `hand_init_pos`.
- **`qpos`/`qvel`** — the recorded pose, restored via `set_env_state` (widths from the
  live sim, never needed sim-free).
- **`rand_vec`** — the task-variation's frozen randomization vector. Each MT1 variation
  positions the *scene bodies* (drawer base, coffee machine, …) and the goal inside
  `reset_model` from this vector, and `set_env_state` does not touch them. Carrying it
  lets `restore` re-run the task's own `reset_model` for the exact recorded variation.

`restore` therefore: (1) injects the recorded `rand_vec` and `reset()`s (the per-task
`reset_model` places the scene bodies + `_target_pos`); (2) `set_env_state((qpos, qvel))`;
(3) restores `data.mocap_pos`; (4) rewrites `_target_pos` + the visible `goal` site and
`mj_forward`s so the observation and rendered goal marker are consistent.

## Success criterion (science constant)

The verdict is **Meta-World's own `info["success"]` flag**, carried in the state and read
back by `eval` as `cur[SUCCESS_IDX] > 0.5` — for all 50 tasks:

```
success = state[39] > 0.5   # the task's own info["success"], carried in the state
```

The flag is written by the collector from the live `info` at each step, and recomputed by
the wrapper via `evaluate_state` after a `restore` (a restored success state must not read
back as a failure). `metrics` reports `obj_to_goal` (‖obs[4:7] − obs[36:39]‖) and
`state_dist` (‖obs − goal_obs‖) as diagnostics only, never as the verdict.

**Why not transcribe distance thresholds.** An earlier version recomputed success as
`‖obs[4:7] − obs[36:39]‖ ≤ threshold` from a transcribed per-task table. That mis-measures
~15 of the 50 tasks: `reach`/`reach-wall` judge the hand (`tcp_center`), the button-press
family / `coffee-button` / `door-lock` / `door-unlock` measure a single axis, `soccer` /
`coffee-pull` / `coffee-push` / `peg-insert-side` weight the axes (peg-insert also uses
`pegHead`, not `pegGrasp`), `faucet-open` offsets the object, and `sweep-into` ignores z.
The native flag is exact for every task and already in the state, so the table was dropped.

Because the verdict is the task's own, the valid plan-time goal source is **`dset_final`**
(goal = a demo's final, successful frame — a real state whose `qpos` renders the object at
the goal). Goals are **not synthesized**: there is no `goal_from_init`, and the env keeps the
base `AgentEnv` `sample_random_goal_state` (which raises), because placing the object at the
goal only in the obs head would leave `qpos` at its start pose, so the rendered goal image
would show the object where it started. The verdict is always read off the *current* state,
never the goal.

Acceptance tests (`tests/envs/test_metaworld.py`, `env`-tier): `restore` an expert
episode's first state and replay its actions → recorded states and frames track; and for
every MT50 task, at every step of a scripted rollout, our verdict equals `info["success"]`,
live and after a restore.

## Deviations

- **One goal camera** (`corner`), rendered upright (Meta-World's raw camera is
  vertically flipped). Multi-camera / depth belong to the collector, not the env.
- **Success is the native flag**, not a re-derived pure function of `(goal, cur)` positions
  (above); this matches the ManiSkill convention of carrying the task's own verdict in the
  state.
- **No goal synthesis** (unlike ManiSkill/OGBench-maze): goals come from `dset_final`, so the
  env has no `goal_from_init` and keeps the base `sample_random_goal_state` (which raises).

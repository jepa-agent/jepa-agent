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

State vector — chosen so `evaluate` is pure-numpy and sim-free regardless of a task's
`qpos`/`qvel` widths:

```
[ mw_obs (39) | native_success (1) | qpos (nq) | qvel (nv) ]
```

Meta-World's 39-D obs is uniform across tasks: end-effector at `obs[0:3]`, the first
object at `obs[4:7]`, and the task goal at `obs[36:39]`. The eval-relevant head (obs +
the native success flag) is at fixed positions; the trailing `qpos`/`qvel` are read back
by `restore` (widths from the live sim, never needed sim-free). `restore` rewrites the
task goal onto `_target_pos` from `obs[36:39]`, because MuJoCo `set_env_state` restores
only `qpos`/`qvel` — without the rewrite a restored state would keep the reset's random
goal draw.

## Success criterion (science constant)

Meta-World's native per-task success is `<object-to-target distance> ≤ threshold`
(`metaworld/envs/sawyer_*_v3.py`, the `"success": float(<dist> <= X)` line). `eval`
**transcribes** this as a pure-numpy check on the state:

```
success = ‖obs[4:7] − obs[36:39]‖ ≤ SUCCESS_THRESH[task]
```

Thresholds are transcribed in `state.py::SUCCESS_THRESH` (e.g. drawer-open 0.03,
button-press 0.02, pick-place 0.07, reach 0.05). `metrics` reports `obj_to_goal` (that
distance) and `state_dist` (‖obs − goal_obs‖).

**Bespoke tasks (native-flag fallback).** A handful of tasks judge success by something
other than that object-to-goal distance — a joint angle (`lever-pull`), a 1-D projection
(`door-open`), a `TARGET_RADIUS` offset (`drawer-close`), or a composite reward flag
(`assembly`, `box-close`, `hammer`, `disassemble`; also `basketball`, `dial-turn`,
`handle-press[-side]`, `handle-pull`, `push`, `stick-pull/push`, `window-open/close`).
These are absent from `SUCCESS_THRESH`, and `eval` falls back to Meta-World's own
`info["success"]` flag carried in the state (`obs`-adjacent column) — exact and still
sim-free. A wrong or missing `SUCCESS_THRESH` key is therefore safe: it degrades to the
exact native flag, never to a wrong verdict.

`goal_from_init(init)` synthesizes a success state (object placed at the goal, flag set,
velocities zeroed); `eval(goal_from_init(s), goal_from_init(s)).success` holds for both
criterion kinds. See `tests/envs/test_metaworld.py::TestSuccessCriterion`.

## Deviations

- **One goal camera** (`corner`), rendered upright (Meta-World's raw camera is
  vertically flipped). Multi-camera / depth belong to the collector, not the env.
- **Success is transcribed where it is a clean object-to-goal distance; native-flag
  otherwise** (above). This differs from a full per-task transcription of all 50 bespoke
  criteria, which several tasks do not reduce to a single distance.
- `goal_from_init`'s `qpos` is the init's (only the obs head is consistent), matching the
  ManiSkill convention for goal states.

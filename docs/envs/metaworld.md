# Meta-World (MT50)

The Meta-World env covers the 50 v3 manipulation tasks of Meta-World, a Sawyer
arm on MuJoCo ≥3.2, behind `MetaworldAgentEnv`. All 50 tasks share one
observation layout, so one env class serves every task, and it renders from
Meta-World's `corner` camera.

Success is Meta-World's own `info["success"]` flag, which the env stores in
the state. The verdict reads the flag from the current state and ignores the
goal state, so it does not check that the episode reached the goal you passed
in.

## Interface

| | |
|---|---|
| registry names | `metaworld_<slug>`, for example `drawer-open-v3` → `metaworld_drawer_open` |
| requires | `jepa-agent[envs-metaworld]`. Meta-World pins `mujoco==3.3.0`, so this extra cannot be installed alongside `envs-isaaclab` |
| state | Meta-World's 39-D observation, the native success flag, then the sim state needed to restore the scene; see State |
| action | 4-D, the Sawyer action space shared by all tasks |
| observation | `visual` (H, W, 3) uint8 corner render at `image_size` (default 224); `proprio` (4,) hand state |
| constructor knobs | `task`, `image_size`, `camera` (default `corner`), `max_episode_steps` (default 200), `seed` |
| per-episode `reset` params | none |
| vectorization | `SyncVectorAgentEnv` only, because MuJoCo with EGL in a subprocess is fragile |

## Simulation

### State

The state vector serves two purposes. Its head lets the env score success in
plain numpy without the sim, and its tail lets a restore reproduce the
recorded scene exactly, not only the arm and object pose.

```
[ mw_obs (39) | native_success (1) | mocap_pos (3) | qpos (nq) | qvel (nv) | rand_vec (nr) ]
```

Meta-World's 39-D observation has the same layout in every task, with the
end-effector at `obs[0:3]`, the first object at `obs[4:7]` and the task goal
at `obs[36:39]`. The success flag follows at index 39. The tail holds the
arm's control target (`mocap_pos`), the joint positions and velocities, and
the task variation's randomization vector (`rand_vec`). The widths of the tail
blocks vary by task, and each collection's manifest records them.

The control target and the randomization vector are what make a restore
exact. Actions move the arm's control target, so a restore that left it at its
default would pull the arm back toward its start on the first action. The
randomization vector places scene bodies such as the drawer base or the
coffee machine, and restore replays it to rebuild the recorded variation.

### Camera

The env renders one goal camera, `corner`, upright, while Meta-World's raw
camera image is flipped vertically.

## Success criterion

The verdict is Meta-World's own `info["success"]` flag for all 50 tasks.

```
success = state[39] > 0.5   # the task's own info["success"], carried in the state
```

The collector writes the flag from the live `info` at each step, and the env
recomputes it after a restore, so a restored success state does not read back
as a failure. The verdict always comes from the current state, never from the
goal. `metrics` reports `obj_to_goal` (‖obs[4:7] − obs[36:39]‖) and
`state_dist` (‖obs − goal_obs‖) as diagnostics only.

The success criterion is a science constant. The env carries the task's own
verdict in the state, the same convention as ManiSkill, rather than computing
it from the goal and current positions.

### Native flag over distance thresholds

A single distance threshold between object and goal would mis-measure about
15 of the 50 tasks, because Meta-World judges them differently.

- `reach` and `reach-wall` judge the position of the hand.
- The button-press family, `coffee-button`, `door-lock` and `door-unlock`
  measure a single axis.
- `soccer`, `coffee-pull`, `coffee-push` and `peg-insert-side` weight the
  axes.
- `faucet-open` offsets the object, and `sweep-into` ignores z.

The native flag is exact for every task and is already in the state, so the
env uses it instead of a per-task threshold table.

The `env`-tier tests in `tests/envs/test_metaworld.py` check both properties.
One restores an expert episode's first state, replays its actions and checks
that the recorded states and frames track. Another runs a scripted rollout of
up to 40 steps for each MT50 task that has a scripted policy, and checks that
the verdict equals `info["success"]` at every step, both live and after a
restore.

## Goals

The valid plan-time goal source is `dset_final`, whose goal is the final,
successful frame of a demo. That frame is a real state whose joints render the
object at the goal.

The env does not synthesize goals, unlike ManiSkill and the OGBench mazes, and
`sample_random_goal_state` raises. A synthesized goal would move the object
only in the observation part of the state. Its joint positions would keep the
start pose, so the rendered goal image would show the object where it
started.

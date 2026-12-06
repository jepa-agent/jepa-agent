# Meta-World (MT50)

The Meta-World env covers the 50 v3 manipulation tasks of Meta-World, with a
Sawyer arm in MuJoCo. All 50 tasks share one observation layout, so one env
class, `MetaworldAgentEnv`, serves every task. It renders from Meta-World's
`corner` camera.

Success is Meta-World's own `info["success"]` flag for the current state. The
verdict ignores the goal state, so it does not check that the episode reached
the goal you passed in.

## Interface

| | |
|---|---|
| registry names | `metaworld_<slug>`, for example `drawer-open-v3` → `metaworld_drawer_open` |
| requires | `jepa-agent[envs-metaworld]`. Meta-World pins `mujoco==3.3.0`, so this extra cannot be installed alongside `envs-isaaclab` |
| state | Meta-World's 39-D observation, the native success flag, then the sim state that restores the scene; see Simulation |
| action | 4-D, the Sawyer action space shared by all tasks |
| observation | `visual` (H, W, 3) uint8 `corner` render at `image_size` (default 224), upright; `proprio` (4,) hand position and gripper |
| constructor knobs | `task`, `image_size`, `camera` (default `corner`), `max_episode_steps` (default 200), `seed` |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 collection of scripted-expert demos from `python -m jepa_agent.data.envs.metaworld_collect`; set `dataset.data_path` |
| vectorization | `SyncVectorAgentEnv` only, because MuJoCo with EGL in a subprocess is fragile |

## Simulation

The head of the state vector lets the env score success in plain numpy,
without the sim. The tail lets a restore rebuild the recorded scene exactly.

```
[ mw_obs (39) | native_success (1) | mocap_pos (3) | qpos (nq) | qvel (nv) | rand_vec (nr) ]
```

Meta-World's 39-D observation has the same layout in every task: the
end-effector at `obs[0:3]`, the first object at `obs[4:7]` and the task goal at
`obs[36:39]`. The success flag follows at index 39. The tail holds the arm's
control target (`mocap_pos`), the joint positions and velocities, and the task
variation's randomization vector (`rand_vec`), which places scene bodies such
as the drawer base. The tail widths vary by task, and each collection's
manifest records them.

A restore rebuilds the scene from the tail in this order.

```python
# MetaworldTask.restore in jepa_agent/envs/metaworld/state.py, without the array
# conversions and the mocap quaternion
u._freeze_rand_vec = True
u._last_rand_vec = rand_vec          # the recorded task variation
u.reset()                            # reset_model places the scene bodies and the goal from it
u.set_env_state((qpos, qvel))        # the recorded arm and object pose
d.mocap_pos[mid] = mocap             # the arm's control target; actions are increments to it
u._target_pos = state[GOAL]          # obs[36:39]
mujoco.mj_forward(m, d)
for name, pos in u._target_site_config:
    d.site(name).xpos = pos[:3]      # the goal marker, placed after the forward
```

## Success criterion

The verdict is Meta-World's own `info["success"]` flag for all 50 tasks.

```
success = state[39] > 0.5   # the task's own info["success"], carried in the state
```

The collector writes the flag from the live `info` at each step, and the env
recomputes it after a restore. `metrics` reports `obj_to_goal`
(‖obs[4:7] − obs[36:39]‖) and `state_dist` (‖obs − goal_obs‖) as diagnostics
only.

The env uses the native flag because about 15 tasks are not judged by an
object-to-goal distance. Some judge the hand, one axis, weighted axes or an
offset object, so a single distance threshold would mis-measure them.

The criterion is a science constant, pinned by
`tests/envs/test_metaworld.py::TestSuccessCriterion`. Change the two together,
with a CHANGELOG entry.

## Goals

Use `task_source=dset_final`, whose goal is the final, successful frame of a
demo. That frame is a real state, so its render shows the object at the goal.

The env does not synthesize goals, and `sample_random_goal_state` raises. A
synthesized goal would move the object only in the observation part of the
state, so the rendered goal image would show the object where it started.

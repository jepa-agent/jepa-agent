# ManiSkill3 tabletop (PickCube / PokeCube / PushCube)

Panda-arm tabletop manipulation from [ManiSkill3](https://github.com/haosulab/ManiSkill)
behind `jepa_agent.envs.maniskill.ManiSkillAgentEnv`. The SAPIEN sim is
constructed lazily on first use, so the wrapper can be built (and its pure
`eval_state` called, e.g. by TD-MPC2's sparse reward inside dataloader
workers) on nodes without Vulkan; stepping and rendering need a
Vulkan-capable GPU node.

| | |
|---|---|
| registry names | `maniskill_pickcube`, `maniskill_pokecube`, `maniskill_pushcube` |
| state | the task's ManiSkill state obs: `qpos(9) + qvel(9) + _get_obs_extra` in insertion order — 42 / 54 / 35 dims (layouts in `envs/maniskill/state.py`) |
| action | `pd_ee_delta_pos` (4d: Δxyz + gripper) for pick; `pd_ee_delta_pose` (7d: Δxyz + Δrotation + gripper) for poke and push — the controllers mmbench2 collected with (`MANISKILL_TASKS` / `tasks.json`), pinned by the expert split's exactly-zero padding past the real width. Each wrapper step applies the action for `action_repeat=2` control steps, the collection's cadence (26 frames = 50-step budget / 2); verified by exact (bitwise qpos) replay of dataset episodes |
| observation | `visual` uint8 HWC from the task's **human render camera** at `image_size` (default 224²) — bitwise-identical to the mmbench2 frames, goal markers visible; `proprio` = zeros(1) placeholder (mmbench2 carries no proprio; models ablate it) |
| shift axes | none |
| per-sample `update_env` | none (raises on non-empty `env_info`) |
| dataset | `jepa_agent.data.envs.maniskill` — the mmbench2 `-full` collections (280 eps × 26 frames) converted to the temporal-straightening layout; actions *outgoing*, padding sliced to the real widths |
| vectorization | no gymnasium vector surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

State restore (`_prepare`): reset with the seed, then overwrite robot
qpos/qvel (via `agent.reset`, which also resets the delta controller's
targets), object/goal poses from the state vector, zeroing object velocities.
Object velocities are not observed, so mid-episode states replay with objects
momentarily at rest.

## Success criteria

Transcribed from each task's `evaluate()` in ManiSkill 3.0.1; computable from
the state vector alone (`is_static` reads the 7 arm-joint velocities,
excluding the 2 gripper fingers). Thresholds are science constants
(`envs/maniskill/state.py`); planning success rates are only comparable
against runs using the same constants.

```
pick:  ‖obj_to_goal_pos‖ ≤ 0.025 m           AND  max|qvel[:7]| ≤ 0.2
push:  ‖obj_xy − goal_xy‖ < 0.1 m            AND  obj_z < 0.025 m (still on the table)
poke:  ‖cube_to_goal_pos[:2]‖ < 0.05 m       AND  max|qvel[:7]| ≤ 0.2
```

`metrics["state_dist"]` is the euclidean distance between the movable
object's position in the current vs. goal state.

Deviation from ManiSkill's own `evaluate()`: PokeCube reads the goal-region
center through the state's `cube_to_goal_pos` (the region itself is not
observed), which is an exact identity, not an approximation.

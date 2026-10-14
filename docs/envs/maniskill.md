# ManiSkill3 tabletop (the eight mmbench2 Panda tasks)

Panda-arm tabletop manipulation from [ManiSkill3](https://github.com/haosulab/ManiSkill)
behind `jepa_agent.envs.maniskill.ManiSkillAgentEnv`. The SAPIEN sim is
constructed lazily on first use, so the wrapper can be built (and its pure
`evaluate` called, e.g. by TD-MPC2's sparse reward inside dataloader
workers) on nodes without Vulkan; stepping and rendering need a
Vulkan-capable GPU node.

| | |
|---|---|
| registry names | `maniskill_pickcube`, `maniskill_pokecube`, `maniskill_pushcube`, `maniskill_pickbanana`, `maniskill_pullcube`, `maniskill_pullcubetool`, `maniskill_reach`, `maniskill_stackcube` |
| state | the task's ManiSkill state obs: `qpos(9) + qvel(9) + _get_obs_extra` in insertion order — pick 42, poke 54, push 35, pick-banana 45, pull 35, pull-tool 39, reach 31, stack 48 dims (layouts in `envs/maniskill/state.py`; each equals the collection's last live state column) |
| action | `pd_ee_delta_pos` (4d: Δxyz + gripper) for pick-cube and reach; `pd_ee_delta_pose` (7d: Δxyz + Δrotation + gripper) for the other six — the controllers mmbench2 collected with (`MANISKILL_TASKS` / `tasks.json`), pinned by the expert split's exactly-zero padding past the real width. Each wrapper step applies the action for `action_repeat=2` control steps, the collection's cadence (26 frames = 50-step budget / 2); verified by exact (bitwise qpos) replay of dataset episodes |
| observation | `visual` uint8 HWC from the task's **human render camera** at `image_size` (default 224²) — bitwise-identical to the mmbench2 frames, goal markers visible; `proprio` = zeros(1) placeholder (mmbench2 carries no proprio; models ablate it) |
| knobs (constructor kwargs) | `task`, `image_size`, `action_repeat`, `max_episode_steps` |
| per-episode `reset` params | none |
| dataset | `jepa_agent.data.envs.maniskill` — the mmbench2 `-full` collections (280 eps × 26 frames) converted by `data.envs.maniskill_convert` into one LeRobot v3.0 dataset per regime; actions *outgoing*, padding sliced to the real widths on load |
| vectorization | no gymnasium vector surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

State restore (`reset`): reset the sim with the seed, then overwrite robot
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
pick:        ‖obj_to_goal_pos‖ ≤ 0.025 m            AND  max|qvel[:7]| ≤ 0.2
push:        ‖obj_xy − goal_xy‖ < 0.1 m             AND  obj_z < 0.025 m (still on the table)
poke:        ‖cube_to_goal_pos[:2]‖ < 0.05 m        AND  max|qvel[:7]| ≤ 0.2
pick-banana: ‖obj_to_goal_pos‖ ≤ 0.025 m            AND  max|qvel[:7]| ≤ 0.2   (PickSingleYCB-v1)
pull:        ‖obj_xy − goal_xy‖ < 0.1 m             (no height check upstream)
pull-tool:   ‖cube_xy − (−0.615, 0)‖ < 0.6 m        (robot base = TableSceneBuilder constant)
reach:       ‖tcp_to_goal_pos‖ ≤ 0.025 m            (mmbench2 Reach-v1)
stack:       ‖(A−B)_xy‖ ≤ ‖(0.02, 0.02)‖ + 0.005    AND  |(A−B)_z − 0.04| ≤ 0.005  AND  max|qvel[:7]| ≤ 0.2
```

`metrics["state_dist"]` is the euclidean distance between the movable
object's position in the current vs. goal state.

Deviations from ManiSkill's own `evaluate()`:

- PokeCube reads the goal-region center through the state's `cube_to_goal_pos`
  (the region itself is not observed) — an exact identity, not an approximation.
- PullCubeTool measures from the robot base, which is not observed; the wrapper
  uses the scene constant `PANDA_BASE_XY = (−0.615, 0)`.
- StackCube upstream also requires cube A static (`lin 1e-2 / ang 0.5`) and
  released; neither cube velocity nor the grasp flag is in the state, so the
  arm-static test stands in for both.

Task provenance: PickSingleYCB-v1 runs with mmbench2's `all_model_ids =
["011_banana"]` (YCB assets: `python -m mani_skill.utils.download_asset ycb`) and
ManiSkill's default `panda_wristcam`; `Reach-v1` is mmbench2's own task, vendored
in `envs/maniskill/tasks.py` (MIT).

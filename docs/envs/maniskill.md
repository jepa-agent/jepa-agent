# ManiSkill3 tabletop (the mmbench2 Panda tasks)

The ManiSkill env covers eight Panda-arm tabletop manipulation tasks from
[ManiSkill3](https://github.com/haosulab/ManiSkill), the ones mmbench2
collected, behind the env class `jepa_agent.envs.maniskill.ManiSkillAgentEnv`.
Its controllers, action cadence and camera match the mmbench2 collections, so
a model trained on that data plans under the conditions it was trained on. A
ninth registry entry, `maniskill_pickcube_pose`, is PickCube under the 7-D
controller of push, pull and poke, so one action space covers the four cube
tasks.

The simulator is built on first use. You can therefore build the env and
score stored states on a node without Vulkan, for example inside dataloader
workers, but stepping and rendering need a GPU node with Vulkan. Rendering
fails with `vk::DeviceLostError` on some H200 nodes, so run planning and
collection on L40S or RTX 6000 nodes; training uses CUDA only.

## Interface

| | |
|---|---|
| registry names | `maniskill_pickcube`, `maniskill_pickcube_pose`, `maniskill_pokecube`, `maniskill_pushcube`, `maniskill_pickbanana`, `maniskill_pullcube`, `maniskill_pullcubetool`, `maniskill_reach`, `maniskill_stackcube` |
| state | the task's ManiSkill state observation: arm qpos (9) and qvel (9), then the task's object and goal entries. Dims: pick (both controllers) 42, poke 54, push 35, pick-banana 45, pull 35, pull-tool 39, reach 31, stack 48 |
| action | `pd_ee_delta_pos` (4-D: Δxyz + gripper) for `maniskill_pickcube` and reach; `pd_ee_delta_pose` (7-D: Δxyz + Δrotation + gripper) for the others, `maniskill_pickcube_pose` included |
| observation | `visual` uint8 HWC at `image_size` (default 224²): the RGB of the cameras in `views`, stacked on the channel axis (the task's human render camera alone by default, with goal markers visible); `proprio` = `zeros(1)` placeholder, because mmbench2 carries no proprioception and models ablate it |
| constructor knobs | `task`, `image_size`, `action_repeat`, `max_episode_steps`, `views`, `hide_goal` |
| per-episode `reset` params | none |
| dataset | the mmbench2 `-full` collections (280 episodes × 26 frames), converted into one LeRobot v3.0 dataset per regime, and the `officialtf` collections of the four cube tasks from ManiSkill3's PPO baselines (see Dataset). Actions are outgoing: the action in row `t` produces the state in row `t + 1` |
| vectorization | no gymnasium vector surface, so `SyncVectorAgentEnv` only |

## Simulation

Each env step applies its action for `action_repeat=2` control steps, which is
the cadence of the collections: an episode's 26 frames span the task's
50-step budget. Dataset actions reproduce the recorded arm pose at repeat 2
and drift by about 0.1 rad at repeat 1.

Restoring a state sets the arm pose and velocity and the object and goal
poses. Object velocities are not part of the state, so a mid-episode state
replays with the objects momentarily at rest.

## Cameras and the goal marker

`views` names the cameras whose RGB each frame stacks on the channel axis, in
order. `side` is the task's human render camera, the view of the mmbench2
collections. `wrist` is a camera on the gripper, at the pose of the RealSense on
ManiSkill's `panda_wristcam` (on `panda_hand`, looking along the fingers, 90°
field of view). Only the sensor is added, so the robot's geometry and dynamics
are those of the plain Panda. `views=["side", "wrist"]` gives six-channel
frames, and `render_view(name)` returns one camera's image of the current
state.

`hide_goal=true` stops rendering the task's goal markers in every view: the
goal site of pick-cube, pick-banana and reach, and the goal region of push,
pull and poke. The markers have no collision shapes, so the state, restore and
success are unchanged, and only the pixels differ. Pull-tool and stack have no
marker and refuse the option.

## Dataset

`officialtf` holds, for PushCube, PullCube, PokeCube and PickCube under the 7-D
controller (`maniskill_pickcube_pose`), 4,032 training episodes in six shards of
672 (`officialtf-0` … `officialtf-5`) and 360 validation episodes
(`officialtf-val`), 49 frames each, recorded with the goal marker hidden. The
policy is ManiSkill3's PPO baseline for the task (`PPOPolicy.official`, its
checkpoint pinned to one Hub commit) with per-episode structured action noise
and per-step action transforms on 30% of steps (the `transformed` collector).
Each split records the settings it was collected with (collector, noise,
`hide_goal`, ManiSkill version, policy revision).

The side views are in the lab's private Hub dataset; fetch them at the commit
the models trained on:

```bash
uv run python -m jepa_agent.hub fetch maniskill --revision 1c0893e8
```

A fetch replaces the old copy but keeps what was added to it locally (rendered
views, caches: anything its checksums do not list). It warns when the kept files
come from another revision: render a view again if the new revision changed its
source frames. An old copy without a checksum list is not deleted but moved
aside to `.<name>.local-<time>`; remove it once nothing in it is needed.

The wrist views are not on the Hub: their lossless video is about five times the
side view's size, 43 GB for the four tasks. Render each one from its fetched
collection on a GPU node, about 6 minutes per shard:

```bash
uv run python -m jepa_agent.data.envs.maniskill.render \
  --collection-dir "$DATASET_DIR/maniskill/pushcube/officialtf-0"
```

This writes the sibling `officialtf-0-wrist` by restoring every recorded state
and capturing the wrist camera, with the source's states, actions and episode
lengths. The task, image size and goal-marker setting come from the recording;
`--task`, `--image-size` and `--hide-goal` are needed only for a collection that
does not record them, and a value that contradicts the recording is refused.
Before writing, the renderer re-renders the view the source records at the
first and last frame of every episode and stops if it differs from the stored
pixels by more than `--max-check-mae` (0.5 of 255), which catches a wrong
setting or a restore that does not reproduce the recording.

A collection dataset config reads both views with `views: [side, wrist]`, which
gives six-channel frames (side, then wrist) to a model that encodes two views.

New collections come from `jepa_agent.data.envs.maniskill.collect.collect`, with
a `CollectionConfig` naming the task, the collector (`policy` or `transformed`),
the splits and their scene seeds, and `hide_goal`.

## Success criterion

Each criterion is transcribed from the task's `evaluate()` in ManiSkill 3.0.1
and is computed from the state vector alone. The arm counts as static when
its 7 joint velocities are at most 0.2, with the 2 gripper fingers left out.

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

`metrics["state_dist"]` is the Euclidean distance between the movable
object's position in the current state and in the goal state.

The thresholds are science constants, because planning success rates are
comparable only between runs that use the same constants.

### Differences from ManiSkill

Three criteria are computed differently from ManiSkill's own `evaluate()`,
because the state vector lacks a quantity that upstream reads. Only the
StackCube change alters the verdict.

- **PokeCube** reads the center of the goal region through the cube-to-goal
  offset in the state, because the region itself is not observed. The result
  is identical to upstream.
- **PullCubeTool** measures from the robot base, which is not observed, so the
  env uses the fixed base position (−0.615, 0) of the ManiSkill table scene.
- **StackCube** upstream also requires cube A to be static (linear velocity
  below 1e-2 and angular velocity below 0.5) and released.
  Neither the cube velocity nor the grasp is in the state, so the arm-static
  test stands in for both.

## Provenance

PickSingleYCB-v1 runs with mmbench2's banana model (`011_banana`) and
ManiSkill's default `panda_wristcam`, and it needs the YCB assets from
`python -m mani_skill.utils.download_asset ycb`. `Reach-v1` is mmbench2's own
task, vendored under the MIT license.

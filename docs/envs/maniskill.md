# ManiSkill3 tabletop (the mmbench2 Panda tasks)

The ManiSkill env covers eight Panda-arm tabletop tasks from
[ManiSkill3](https://github.com/haosulab/ManiSkill), the ones mmbench2
collected. The env class is `jepa_agent.envs.maniskill.ManiSkillAgentEnv`, and
its controllers, action cadence and camera match the mmbench2 collections. A
ninth registry entry, `maniskill_pickcube_pose`, is PickCube under the 7-D
controller of push, pull and poke, so one action space covers the four cube
tasks.

The simulator is built on first use, so you can score stored states on a node
without Vulkan, for example in dataloader workers. Stepping and rendering need
a GPU node with Vulkan. Rendering fails with `vk::DeviceLostError` on some H200
nodes, so run planning and collection on L40S or RTX 6000 nodes. Training uses
CUDA only.

## Interface

| | |
|---|---|
| registry names | `maniskill_pickcube`, `maniskill_pickcube_pose`, `maniskill_pokecube`, `maniskill_pushcube`, `maniskill_pickbanana`, `maniskill_pullcube`, `maniskill_pullcubetool`, `maniskill_reach`, `maniskill_stackcube` |
| state | the task's ManiSkill state observation: arm qpos (9) and qvel (9), then the task's object and goal entries. Dims: pick (both controllers) 42, poke 54, push 35, pick-banana 45, pull 35, pull-tool 39, reach 31, stack 48 |
| action | `pd_ee_delta_pos` (4-D: Δxyz + gripper) for `maniskill_pickcube` and reach; `pd_ee_delta_pose` (7-D: Δxyz + Δrotation + gripper) for the others, `maniskill_pickcube_pose` included |
| observation | `visual` uint8 HWC at `image_size` (default 224), the RGB of the cameras in `views` stacked on the channel axis; `proprio` = a `zeros(1)` placeholder, because mmbench2 has no proprioception |
| constructor knobs | `task`, `image_size`, `action_repeat` (default 2), `max_episode_steps` (default 1000), `views` (default `["side"]`), `hide_goal` (default false) |
| per-episode `reset` params | none |
| dataset | one LeRobot v3.0 dataset per collection regime; see [Dataset](#dataset). Actions are outgoing: the action in row `t` produces the state in row `t + 1` |
| vectorization | no gymnasium vector surface, so `SyncVectorAgentEnv` only |

## Simulation

Each env step applies its action for `action_repeat=2` control steps, the
cadence of the mmbench2 collections, whose 26 frames span the task's 50-step
budget. Keep it at 2: at repeat 1, dataset actions drift from the recorded arm
pose by about 0.1 rad.

A restore resets the scene with the episode's seed, then writes the state into
it.

```python
# ManiSkillAgentEnv.reset and ManiSkillTask.restore, in jepa_agent/envs/maniskill/,
# without the tensor conversions
self._reset_sim(seed)                            # the task's own episode init for seed
base.agent.reset(state[lay["qpos"]])             # arm pose; also resets the controller
base.agent.robot.set_qvel(state[lay["qvel"]])    # arm velocity
self._restore_actors(base, state)                # object and goal poses, velocities zeroed
```

Object velocities are not in the state, so a mid-episode state replays with the
objects momentarily at rest.

### Cameras and the goal marker

`views` names the cameras whose RGB each frame stacks, in order.

- `side` is the task's human render camera, the view of the mmbench2
  collections.
- `wrist` is a camera on the gripper, at the pose of the RealSense on
  ManiSkill's `panda_wristcam`, looking along the fingers with a 90° field of
  view. Only the sensor is added, so the robot is the plain Panda.

`views=["side", "wrist"]` gives six-channel frames, and `render_view(name)`
returns one camera's image of the current state.

`hide_goal=true` stops rendering the task's goal markers in every view: the
goal site of pick-cube, pick-banana and reach, and the goal region of push,
pull and poke. The markers have no collision shapes, so only the pixels change.
Pull-tool and stack have no marker and refuse the option.

## Success criterion

Each criterion is transcribed from the task's `evaluate()` in ManiSkill 3.0.1
and is computed from the state vector alone. The arm counts as static when its
7 joint velocities are at most 0.2, leaving out the 2 gripper fingers.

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

`metrics["state_dist"]` is the distance between the movable object's position
in the current state and in the goal state.

The thresholds are science constants, pinned by the `TestSuccessCriterion`
classes in `tests/envs/test_maniskill.py`. Change them together with the tests,
with a CHANGELOG entry.

### Differences from ManiSkill

Three criteria differ from ManiSkill's own `evaluate()`, because the state
vector lacks a quantity that upstream reads. Only the StackCube change can
alter the verdict.

- **PokeCube** reads the center of the goal region through the cube-to-goal
  offset in the state. The result is identical to upstream.
- **PullCubeTool** measures from the robot base, which is not in the state, so
  the env uses the table scene's fixed base position (−0.615, 0).
- **StackCube** upstream also requires cube A to be static and released. The
  state has neither the cube velocity nor the grasp, so the arm-static test
  stands in for both.

## Dataset

There are two families of collections.

- The mmbench2 `-full` collections (280 episodes × 26 frames), converted into
  one LeRobot v3.0 dataset per regime.
- `officialtf`, for PushCube, PullCube, PokeCube and PickCube under the 7-D
  controller (`maniskill_pickcube_pose`). Each task has 4,032 training
  episodes in six shards of 672 (`officialtf-0` … `officialtf-5`) and 360
  validation episodes (`officialtf-val`), 49 frames each, recorded with the goal
  marker hidden.

The `officialtf` policy is ManiSkill3's PPO baseline for the task, its
checkpoint pinned to one Hub commit. The `transformed` collector adds
per-episode structured action noise and transforms the action on 30% of steps.
Each split records the settings it was collected with.

```text
# sketch of the transformed collector in _collect, jepa_agent/data/envs/maniskill/collect.py,
# with the CollectionConfig defaults
noise = noise_modes[seed % 4]              # none, gaussian, ou or mixture, for the whole episode
alpha = uniform(0.3, 0.9)                  # per episode, for mixture
every step:
    a = policy.act(state)                  # sampled, or the mean with deterministic=True
    gaussian:  a = a + 0.15 · N(0, I)
    ou:        z = 0.8 · z + 0.15 · sqrt(1 − 0.8²) · N(0, I);  a = a + z
    mixture:   a = alpha · a + (1 − alpha) · uniform(−1, 1)
    a = clip(a, −1, 1)
    with probability 0.3:                  # transform_prob
        a = one transform of a, picked uniformly   # scale, dropout, flip, zero, repeat previous
```

### Fetching the side views

The side views are in the lab's private Hub dataset. Fetch them at the commit
the models trained on:

```bash
uv run python -m jepa_agent.hub fetch maniskill --revision 1c0893e8
```

A fetch replaces the old copy but keeps files added to it locally, such as
rendered views, and warns if they come from another revision. An old copy
without a checksum list is moved aside to `.<name>.local-<time>`.

### Rendering the wrist views

The wrist views are not on the Hub, because their lossless video takes 43 GB for
the four tasks, about five times the side views. Render each shard from its
fetched collection on a GPU node, in about 6 minutes:

```bash
uv run python -m jepa_agent.data.envs.maniskill.render \
  --collection-dir "$DATASET_DIR/maniskill/pushcube/officialtf-0"
```

This writes the sibling `officialtf-0-wrist` by restoring every recorded state.
The task, image size and goal-marker setting come from the recording. Pass
`--task`, `--image-size` and `--hide-goal` only for a collection that does not
record them. Before writing, the renderer re-renders the recorded view at each
episode's first and last frame. It stops if the result differs from the stored
pixels by more than `--max-check-mae` (0.5 of 255).

A dataset config reads both views with `views: [side, wrist]`, which gives
six-channel frames, side then wrist.

### New collections

New collections come from `jepa_agent.data.envs.maniskill.collect.collect`,
with a `CollectionConfig` naming the task, the collector (`policy` or
`transformed`), the splits and their scene seeds, and `hide_goal`. This one
writes a train and a val split of PushCube on a GPU node.

```python
from pathlib import Path

from jepa_agent.data.envs.maniskill.collect import CollectionConfig, Collector, Split, collect

collect(CollectionConfig(
    output=Path("/data/maniskill/pushcube/mine"),
    task="maniskill_pushcube",
    collector=Collector.TRANSFORMED,
    # Split(name, first scene seed, episodes); None continues after the previous split
    splits=(Split("train", 0, 672), Split("val", None, 60)),
    hide_goal=True,
))
```

## Provenance

PickSingleYCB-v1 runs with mmbench2's banana model (`011_banana`) and
ManiSkill's default `panda_wristcam`. It needs the YCB assets from
`python -m mani_skill.utils.download_asset ycb`. `Reach-v1` is mmbench2's own
task, vendored under the MIT license.

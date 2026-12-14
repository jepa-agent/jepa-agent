# Egocentric PointMaze

`PointMazeAgentEnv(view="egocentric")` gives the [point maze](pointmaze.md) a
first-person camera and reversible unicycle controls, thrust and turn. The
`point_maze_ego` and `point_maze_medium_ego` config groups set the driving
defaults below, with maze cells two world units wide.

<video controls autoplay loop muted playsinline width="100%" src="../assets/data/point_maze_ego_umaze.mp4"></video>

*Parts of four training trajectories in the first-person U-maze.*

<video controls autoplay loop muted playsinline width="100%" src="../assets/data/point_maze_ego_medium.mp4"></video>

*Parts of four training trajectories in the first-person Medium maze.*

## Interface

| | |
|---|---|
| registry names | `point_maze`, `point_maze_medium` with `view=egocentric`; config groups `point_maze_ego`, `point_maze_medium_ego` |
| state | `[x, y, vel_x, vel_y, heading, cos(heading), sin(heading)]` |
| action | `(thrust, turn)` in [−1, 1] × [−1, 1]; `forward_only=true` limits thrust to [0, 1] |
| observation | `visual` uint8 HWC first-person render at `render_size` (default 224); `proprio` = state. The training example is pixels only |
| constructor knobs | the [geometry and dynamics options](#geometry-and-dynamics), plus `wall_style`, `wall_seed`, `n_landmarks` and `success_heading_tol` |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 root whose `train/` and `val/` each hold one long driving trajectory; see [Dataset](#dataset) |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

## Simulation

### Geometry and dynamics

| Option | Default | Meaning |
| --- | --- | --- |
| `maze_scale` | 2.0 in the ego configs, 1.0 in the API and CLI | Horizontal cell size |
| `agent_radius` | 0.25 | Collision sphere radius; the mass does not depend on it |
| `ego_cam_back` | 0.10 | Camera setback along the heading |
| `ego_cam_height` | 0.3 | Camera height, independent of scale |
| `ego_fovy` | 120 | Vertical field of view in degrees |
| `action_mode` | `unicycle` | Action columns `(thrust, turn)` |
| `forward_only` | false | True limits thrust to [0, 1] and removes backward velocity |
| `max_turn` | π/10 | Heading change per raw env step at full turn |
| `lateral_damping` | 1.0 | Fraction of sideways velocity removed after each heading update |
| `motor_gear` | 200 | Force per unit thrust |
| `damping_scale` | 20 | Joint damping, against a base of 1 |
| `density_scale` | 1.0 | Scale on the nominal mass |
| `max_speed` | 10 | Speed cap at each physics tick |
| `wall_friction` | 1.0 | Sliding friction between the agent and the walls |
| `success_radius` | 1.0 in the ego configs, `0.5 * maze_scale` in the API | Position success radius |

Each raw env step integrates five physics ticks of 0.01 s. At zero thrust the
agent can still turn, and joint damping slows it rather than stopping it at
once. Cell `c` has its center at qpos `maze_scale * (c − 0.2)`. Walls and wall
decals scale with `maze_scale`, and heights do not.

### Wall appearance

`wall_style` is `uniform`, `sparse`, `dense` or `unique`, and the ego configs
use `unique`.

- `sparse` marks four adjacent wall cells on the U-maze and six on Medium.
  `n_landmarks` changes the count.
- `unique` gives each wall face its own fixed colour and pattern.

`wall_seed` sets the appearance independently of the rollout seed.

### World action mode

`action_mode=world` keeps the egocentric camera but takes world-axis forces as
actions. Its API defaults are the top-down ones: gear 100, joint damping 1 and
per-axis velocity clipping. To switch a driving config to world mode, also set
`forward_only=false` and choose matching dynamics and dataset paths.

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < success_radius   (1.0, half a cell, in the ego configs)
```

`success_heading_tol`, in radians, also requires the wrapped heading error to
be within the tolerance. `metrics` always reports `heading_error`,
`position_success`, `strict_position_success` at radius 0.5 and
`pose_success_30deg`, which needs the primary radius and a heading within 30°.

## Goals

`task_source=random_state` draws starts and goals as below.

```text
# sketch of PointMazeAgentEnv.sample_random_start_state and sample_random_goal_state
def ego_state(rs):
    cell = a walkable cell, uniformly
    xy = a uniform point in cell, redrawn until it clears the walls by 0.10 beyond agent_radius
    heading = rs.uniform(−π, π)
    return [xy, 0, 0, heading, cos(heading), sin(heading)]   # world mode: 0, 0 last

rs = RandomState(seed)
start = ego_state(rs)
goal = ego_state(rs), redrawn up to 10,000 times until ‖goal[:2] − start[:2]‖ > success_radius
```

Planning uses recorded goals (`task_source=pointmaze_recorded`), a recorded
start pose and the pose `goal_H` raw env steps later on the same trajectory.

```text
# sketch of recorded_pairs in jepa_agent/planning/pointmaze_sampling.py
steps = goal_H // frameskip                   # stored frames from start to goal
for each of the n_evals tasks, up to 10,000 draws:
    episode = a trajectory longer than steps, uniformly
    start = rng.randint(0, length(episode) − steps − 1)
    goal = states[episode, start + steps]
    if min_goal_distance > 0:                 # otherwise the first draw is kept
        redraw if ‖goal[:2] − states[episode, start][:2]‖ < min_goal_distance
        redraw if (episode, start) is already a task
raise if fewer than n_evals tasks were found
```

`min_goal_distance` is in world units, 2 per cell in the ego configs. The
first-person protocol uses 4 on the U-maze, 6 on Medium and 0 for 25-step
goals. Save the sampled `task_spec.npz` to reuse the same tasks across
planners.

## Dataset

### Paper collections

`projects/svreg/collect_pointmaze_ego.sh` collects the paper's first-person maze
datasets. For each maze it collects one training trajectory (seed 0; 5,000
stored frames on the U-maze, 20,000 on Medium) and one 5,000-frame validation
trajectory (seed 42). It uses unique walls, `drive`
exploration with rougher noise (`thrust_ar` 0.6, `turn_ar` 0.5, `thrust_noise`
0.5, `turn_noise` 0.6) and `--escape`. Each pair is packed into
`$DATASET_DIR/point_maze_ego_<maze>_unique`.

```bash
source env.sh
bin/ja submit -- bash projects/svreg/collect_pointmaze_ego.sh
```

`MAZES` selects the mazes, and `KEEP_RAW=1` keeps the raw collections.

### Single collections

`python -m jepa_agent.data.envs.point_maze_ego.collect` writes one trajectory
in the raw tensor layout,
with a `manifest.json`. Each stored action is a block of five raw
`(thrust, turn)` pairs, the outgoing actions of that frame. This collection
takes 20,000 raw steps and stores 4,000 frames:

```bash
python -m jepa_agent.data.envs.point_maze_ego.collect --output "$DATASET_DIR/pointmaze_audit" \
  --maze u_maze --view egocentric --maze-scale 2 \
  --wall-style sparse --exploration drive \
  --seed 0 --frames 4000 --frameskip 5
```

The loaders read LeRobot v3.0, so pack a train and a val collection into one
root. Packing is lossless.

```bash
python -m jepa_agent.data.envs.point_maze_ego pack \
  --train "$DATASET_DIR/raw/train" --val "$DATASET_DIR/raw/val" \
  --out "$DATASET_DIR/point_maze_ego_umaze_custom"
```

### Exploration policies

`--exploration` selects how actions are generated.

- `drive`, the default for unicycle collection, ignores the scene and runs the
  reflected AR(1) process below at every raw env step. It drives forward 80% of
  the time. `--forward-only` disables reversals, and `--drive-config` takes
  JSON overrides of the `DriveConfig` fields.
- `reflex_drive` casts nine rays from −90° to +90° before each raw step and
  holds a random open direction for 10-30 steps. It slows for sharp turns and
  close walls, and turns in place at a dead end. `--reflex-config` takes JSON
  overrides.
- `mixture` switches between `drive` and `reflex_drive` in segments of 50-200
  raw steps. Each segment is `drive` with probability `drive_share`, 0.5 by
  default (`--mixture-config '{"drive_share": 0.7}'`).
- `iid` samples each action uniformly from the env's action box.

```python
# Drive.action in jepa_agent/envs/pointmaze/driving.py; c is the DriveConfig, defaults on the right
if not c.forward_only and self.rng.uniform() < c.reversal_rate * (1 if self.direction == 1 else 4):
    self.direction *= -1  # 0.01 to reverse, 0.04 to come back
mean = np.array([self.direction * c.thrust_mean, 0.0])  # thrust_mean 0.6
self.previous = reflect(  # reflected into the action box
    mean
    + np.array([c.thrust_ar, c.turn_ar]) * (self.previous - mean)  # 0.95, 0.85 ** (1 / 5)
    + np.array([c.thrust_noise / np.sqrt(3), c.turn_noise])  # 0.12, 0.0876
    * self.rng.standard_t(c.innovation_df, 2),  # df 2
    np.array([0.0 if c.forward_only else -1.0, -1.0]),
    np.ones(2),
)
```

`--escape`, off by default, adds stall recovery to `drive` and `mixture`.
After ten steps below speed 0.1, it reverses for 5-10 steps, then turns in
place until the way ahead is clear or 40 steps pass.

`manifest.json` records every env, action and sampling setting and
`dynamics_version=ego-driving-v1`. Its `diagnostics` block summarizes stalls,
wall contact, cell coverage, speeds and actions over every raw step.

## Usage

### Training and planning

```bash
python projects/temporal-straightening/train.py \
  --config-dir src/jepa_agent/configs --config-name train_point_maze_ego
python projects/temporal-straightening/plan.py \
  --config-dir src/jepa_agent/configs --config-name plan_point_maze_ego \
  ckpt_path=/path/to/checkpoint.pt
```

For Medium, add `env=point_maze_medium_ego dataset=point_maze_medium_ego` to
both commands and `min_goal_distance=6.0` when planning.

`dataset.data_path` names the packed root. The splits may share an appearance
seed but should use different rollout seeds.

Training uses model frameskip 1, because stored frames are already five env
steps apart. Actions are raw by default. With
`dataset.normalize_action=true` they are scaled with the training trajectory's
mean and std per raw column (thrust, turn), and planning takes the statistics
from the checkpoint. Planning steps the env at frameskip 5, so one 10-D model action is
five raw 2-D actions. With `raw_action_low` and `raw_action_high` left null,
planner actions are clamped to the manifest's action range. The plan config
uses `goal_H=50`, a planner horizon of 50 and five executed steps per replan.

### Cost-geometry probe

`python -m jepa_agent.evaluation.pointmaze_cost_geometry` compares a
checkpoint's planning cost with maze distances. `--run` is required: the probe reads
the maze scale and agent radius from the run's Hydra config, and `--maze-scale`
and `--agent-radius` only override those values. It reads frames from a raw collection, so pass the
validation collection as `--valid-data` (`KEEP_RAW=1` keeps it).

Unlike `min_goal_distance`, the pair subsets are set in maze cells. The
`geo<N>` block keeps pairs at least N cells apart by path (`--min-geodesic`,
default 3). Wall-crossing pairs are under `--wall-max-euclidean` cells apart in
a straight line and over `--wall-min-geodesic` cells by path (defaults 1 and
2).

### Rollout videos

`scripts/diagnostics/render_pointmaze_rollout.py` renders raw steps at 20 fps, the ego view
beside a top-down map with heading, velocity and action overlays. It needs the
`eval` extra and a MuJoCo rendering backend.

```bash
MUJOCO_GL=egl python scripts/diagnostics/render_pointmaze_rollout.py \
  "$DATASET_DIR/pointmaze_audit" --output rollout.mp4 --max-steps 1800
```

To render a planning episode, plan with `save_latents=true n_plot_samples=1`
and pass the latent dump instead of a collection. Add `--manifest` with the
collection's `manifest.json`, and `--task-spec` with the run's `task_spec.npz`
for the starting pose, unless the dump includes raw `states`.

### Render checks

The render tests are opt-in:

```bash
POINTMAZE_RENDER_SMOKE=1 MUJOCO_GL=egl uv run --no-sync pytest \
  tests/envs/test_pointmaze_ego.py tests/envs/test_pointmaze_unique_walls.py \
  tests/data/test_pointmaze_ego_collection.py
```

Before a larger collection, run these tests and a 20k-step collection for each
maze and seed, then check its diagnostics and watch a rollout video.

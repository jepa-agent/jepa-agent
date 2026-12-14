# Egocentric PointMaze driving toolkit

`PointMazeAgentEnv(view="egocentric")` provides a first-person camera and
reversible unicycle controls. The shared U-maze and medium configuration groups
select two-unit cells. Top-down PointMaze retains its original defaults and
sampling stream. There is no separate legacy egocentric preset.

## Geometry and dynamics

| Option | Egocentric driving default | Meaning |
| --- | --- | --- |
| `maze_scale` | API/CLI: 1.0; shared ego configs: 2.0 | Horizontal cell size |
| `agent_radius` | 0.25 | Collision sphere radius; mass independent of radius |
| `ego_cam_back` | 0.10 | Camera setback along heading |
| `ego_cam_height` | 0.3 | Camera height, independent of scale |
| `ego_fovy` | 120 | Vertical field of view in degrees |
| `action_mode` | `unicycle` | Raw columns `(thrust, turn)` |
| `forward_only` | false | Thrust and turn bounds `[-1,1]`; true restricts thrust to `[0,1]` and suppresses negative longitudinal velocity |
| `max_turn` | π/10 | Heading increment per raw env step at full turn |
| `lateral_damping` | 1.0 | Remove lateral velocity after heading update |
| `motor_gear` | 200 | Force per unit motor control |
| `damping_scale` | 20 | Joint damping (base damping is 1) |
| `density_scale` | 1.0 | Scale the nominal radius-independent mass |
| `max_speed` | 10 | Euclidean speed cap at each physics tick |
| `wall_friction` | 1.0 | Sliding friction on explicit agent–wall pairs, `condim=3` |
| `success_radius` | `0.5 * maze_scale` | Position success radius; ego configs use 1.0 |

Each raw environment step integrates five 0.01-second physics ticks. Turning at
zero thrust is allowed. Zero thrust decelerates through joint damping; it does
not stop a moving agent instantly. Wall normal and friction forces are handled
by MuJoCo, without a custom wall-velocity projection. Ground and visual-only
geometry retain their contact settings.

`cell_center` in `envs/pointmaze/geometry.py` defines horizontal coordinates:
qpos centres are `maze_scale * (cell - 0.2)`, world centres are
`maze_scale * (cell + 1)`, and the particle origin is `1.2 * maze_scale`.
Collision walls, visual extensions and unique-wall decals share this transform;
vertical sizes and camera height are unchanged. The sampler chooses a walkable
cell uniformly, then samples uniformly within it with rejection below 0.10
surface clearance. Collection starts at rest with uniform heading. Recorded
states retain their velocities and headings when restored.

Wall appearances are `uniform`, `sparse`, `dense`, or `unique`. Sparse landmarks
select four adjacent wall cells in U-maze or six in medium by default;
`n_landmarks` overrides the count. Unique walls use deterministic per-face colour
and pattern decals. `wall_seed` controls appearance independently of rollout RNG.

The explicit `world` action mode remains available for egocentric observations;
its controls are world-axis forces. Direct API defaults for that mode retain
gear 100, joint damping 1 and componentwise velocity clipping. When overriding
a driving config to world mode, also set `forward_only=false` and choose matching
geometry/dynamics and dataset paths. `forward_only=false` permits reverse
unicycle thrust. `drive` reverses by default; `reflex_drive` generates forward thrust.

## Collection and diagnostics

Set `DATASET_DIR` to the collection destination. The site-neutral launcher
collects, for each maze, one training trajectory (seed 0; 5,000 stored frames on
U-maze, 20,000 on Medium) and one 5,000-frame validation trajectory (seed 42),
with unique walls, `drive` exploration with the rough-driving overrides
(`thrust_ar` 0.6, `turn_ar` 0.5, `thrust_noise` 0.5, `turn_noise` 0.6) and
`--escape`. It packs each pair into a LeRobot v3.0 root,
`$DATASET_DIR/point_maze_ego_<maze>_unique` (`MAZES` selects mazes, `KEEP_RAW=1`
keeps the raw collections). These settings follow the paper's first-person maze protocol.

```bash
source env.sh
bin/ja submit -- bash projects/svreg/collect_pointmaze_ego.sh
```

For an individual 20,000-raw-step collection (4,000 stored frames):

```bash
python -m jepa_agent.data.envs.point_maze_ego.collect --output "$DATASET_DIR/pointmaze_audit" \
  --maze u_maze --view egocentric --maze-scale 2 \
  --wall-style sparse --exploration drive \
  --seed 0 --frames 4000 --frameskip 5
```

`drive` is the default for unicycle collection. It samples actions independently
of the scene at every raw env step, starting from `(0.6, 0)`. The target direction
switches forward → reverse with probability 0.01 per step and reverse → forward
with probability 0.04 (80% forward target occupancy). Thrust follows
`mean + 0.95 * (previous - mean) + (0.12 / sqrt(3)) * StudentT(2)`, with signed
mean ±0.6, restoring the historical drive2 thrust process. Turn remains
`0.85**(1/5) * previous + 0.0876 * StudentT(2)`. Actions reflect into
`[-1,1] × [-1,1]`; the reflected action becomes the next AR state.
`--forward-only` disables target reversals and reflects thrust into `[0,1]`.
`--drive-config` accepts JSON overrides; the manifest records parameters,
initial action, bounds, reflection, cadence and state independence.

`--exploration mixture` draws segment lengths uniformly from 50–200 raw env
steps. At each boundary it selects drive with probability `drive_share` (default
0.5), otherwise reflex; adjacent segments may select the same sampler. This
weighted selection permits configurable long-run shares while retaining the
same duration distribution for both samplers. Set
`--mixture-config '{"drive_share": 0.7}'` to change the share. Independent policy
RNG streams and policy states persist across segments. Diagnostics record
segment labels, executed lengths (the last may be truncated), and step shares.

`--escape` is off by default and applies to drive or mixture. After ten completed
consecutive env steps below speed 0.1, it reverses at thrust −0.5 for a uniformly
sampled 5–10 steps with a random fixed turn sign, then turns in place. With
forward-only bounds it turns in place from the start. Forward clearance >1.0
(`ReflexConfig.open_clearance`) releases recovery even when stationary; speed
alone does not release it. A hard 40-step cap also releases recovery and resets
the stall counter, allowing ten sampler steps before retrying. Clearance releases
a reversing attempt only after its sampled backing duration. The base sampler
continues updating while escape overrides actions. Escape counts and
release reasons are recorded separately from base sampler shares.

`reflex_drive` remains an explicit option. It casts nine rays from −90° to +90° with range
4.0 against wall boxes expanded by the radius, immediately before each raw
step. Open-direction choices are randomized and held for 10–30 steps. Sharp
turns limit thrust to 0.2; forward clearance below `0.4 + 0.26 * speed` reduces
thrust further. Dead ends and stalled frontal stops latch a deterministic turn
direction with zero thrust until the centre ray reaches `open_clearance` (1.0).
Recovery resets the target to that opening and resumes forward thrust. Rays
starting inside a radius-expanded wall box permit motion away from the physical
wall, including at conservative square corners and small contact penetrations.
Pause durations include braking time, so waiting for a stationary turn is bounded.

Noise is AR(1), with coefficients 0.90/0.85 and Student-t(df=3) innovation
multipliers 0.08/0.15 for thrust/turn. Cruise thrust is 0.6, and values reflect
into `[0,1] × [-1,1]`. Short 3–8-step uniform-box bursts bypass avoidance;
a per-step initiation probability of 0.01 targets roughly 5% burst occupancy.
Occasional zero-thrust stops and stationary turns use initiation probabilities
0.005 each. `ReflexConfig` exposes policy parameters (`--reflex-config` accepts a JSON object
of overrides), all serialized under
`reflex_drive`. Rays and policy state are collection-only, never model inputs.
`exploration=iid` samples independently from the environment's legal box.

`python -m jepa_agent.data.envs.point_maze_ego.collect` writes one trajectory in the
raw tensor layout: `states.pth`, `actions.pth`, `seq_lengths.pth`, and
`obses/episode_000.pth`. Each
stored action is an outgoing block of five raw `(thrust, turn)` pairs; the final
endpoint is not stored. The collector generates, executes and records each raw
action in sequence. Existing destinations are never overwritten. The loaders
read LeRobot v3.0, so a train/val pair of raw collections is packed into one
root, losslessly and with both manifests in the split sidecars:

```bash
python -m jepa_agent.data.envs.point_maze_ego pack \
  --train "$DATASET_DIR/raw/train" --val "$DATASET_DIR/raw/val" \
  --out "$DATASET_DIR/point_maze_ego_umaze_custom"
```

`manifest.json` records geometry, dynamics, camera/appearance, actual action
bounds, cadence, sampling parameters and `dynamics_version=ego-driving-v1`.
Its `diagnostics` block summarizes every raw step:

- Stall share (steps in runs of at least 20 steps below speed 0.1) and longest
  consecutive low-speed run.
- Surface contact share (clearance ≤0.02), native solver wall-contact share,
  and their union (`wall_contact_share`).
- Open-space velocity–heading angle median/p95 (speed >0.5, clearance >0.25).
  Reverse share uses all moving steps (speed ≥0.1), with velocity opposite the
  heading; empty populations are null. Low-speed share also includes short stalls.
- Cell counts, cell coverage, normalized occupancy entropy and speed quantiles.
- Ten-bin action histograms, action deciles, a 5×5 joint histogram, and occupied
  joint-bin share; mean/median/p95/max within-block coordinate ranges. Incomplete
  trailing blocks are excluded from range statistics.

## Loading, training and planning

Use the packaged `train_point_maze_ego` and `plan_point_maze_ego` examples,
which reuse the temporal-straightening entry points. For Medium, override both
`env=point_maze_medium_ego dataset=point_maze_medium_ego` and set
`min_goal_distance=6.0` when planning:

```bash
python projects/temporal-straightening/train.py \
  --config-dir src/jepa_agent/configs --config-name train_point_maze_ego
python projects/temporal-straightening/plan.py \
  --config-dir src/jepa_agent/configs --config-name plan_point_maze_ego \
  ckpt_path=/path/to/checkpoint.pt
```

`dataset.data_path` names the packed root; its `train/` and `val/` trajectories
are the two splits, unsplit. The ego loader requires the packed manifests,
validates train/validation compatibility and configured environment options, and
rejects illegal recorded actions. Planning additionally checks the
constructed simulator against the manifest. Appearance seeds may match across
splits; rollout seeds should differ.

Training uses model frameskip 1 because frames are stored five env steps apart.
Planning uses frameskip 5 with raw 2-D statistics, tiled into 10-D model blocks
in thrust/turn order. `ActionSpaceSpec` converts bounds through normalization.
When `raw_action_low` and `raw_action_high` are null, planning on an egocentric
collection clamps the planner's actions to the manifest's action range. The environment rejects
malformed/nonfinite actions and clips finite actions to its authoritative bounds.

The planning example uses `goal_H=50` raw env steps, planner horizon 50 and five
executed steps per replan. `min_goal_distance=4` filters recorded-pose pairs by
Euclidean distance at the fixed offset. The distance is in world units, where one
maze cell is `maze_scale` world units (2 here), unlike the cost-geometry probe,
whose thresholds are in cells. The paper's first-person protocol uses 4 on
U-maze (2 cells), 6 on Medium (3 cells) and 0 for 25-step goals.

Sampling allows up to 10,000 draws per accepted pair. The log reports accepted/attempted pairs and raises
when too few distinct far pairs are found. Deduplication applies only when
`min_goal_distance > 0`; at zero, duplicate pairs are allowed.
Sampling never lengthens the requested horizon.
Persist a sampled `task_spec.npz` to reuse identical tasks across planners.

Evaluation reports primary position success, `strict_position_success` at radius
0.5, heading error and `pose_success_30deg` (primary radius plus 30° heading).
`success_heading_tol` optionally makes heading part of primary success.
With `with_target=false`, the inherited simulator reward uses the hidden
`OFF_TARGET` location. Planning success uses the supplied goal state and
configurable position radius.

`python -m jepa_agent.evaluation.pointmaze_cost_geometry` accepts a Hydra run
config and uses its scale and radius. It reads frames from a raw collection, so
pass `--valid-data` with the validation collection (`KEEP_RAW=1` keeps it). `MazeGrid` also accepts explicit
`maze_scale`, `offset`, and `agent_radius`; distances are physical units and
wall erosion prevents diagonal corner cutting. CLI overrides are `--maze-scale`,
`--coordinate-offset`, and `--agent-radius`. The pair subsets are set in maze cells, so
they mean the same layout distance at any scale. The `geo<N>` block keeps pairs
whose path distance is at least N cells, with no upper limit (`--min-geodesic`,
default 3, so `geo3`). Wall-crossing pairs are under `--wall-max-euclidean`
cells apart in a straight line and over `--wall-min-geodesic` cells by path
(defaults 1 and 2).

## Videos and cluster checks

Render a raw-step rollout with ego view, top-down walls, heading/velocity arrows,
thrust/turn, speed and clearance:

```bash
MUJOCO_GL=egl python scripts/diagnostics/render_pointmaze_rollout.py \
  "$DATASET_DIR/pointmaze_audit" --output rollout.mp4 --max-steps 1800
```

Planning latent dumps include `exec_actions`. Use the same renderer with the NPZ
path, `--task-spec /path/to/task_spec.npz` for its recorded starting pose, and
`--manifest /path/to/matching/manifest.json`. Dumps that include raw `states`
can omit `--task-spec`. Enable
`save_latents=true n_plot_samples=1` in planning to produce the dump. Output is
20 fps, so 1,800 raw steps give 90 seconds. Video encoding requires the `eval`
extra and an available MuJoCo rendering backend.

Headless tests cover physics, sampling, manifests, bounds and sequential
collection. Rendering is opt-in:

```bash
POINTMAZE_RENDER_SMOKE=1 MUJOCO_GL=egl uv run --no-sync pytest \
  tests/envs/test_pointmaze_ego.py tests/envs/test_pointmaze_unique_walls.py \
  tests/data/test_pointmaze_ego_collection.py
```

Before a larger collection, run the render smoke checks, a 20k-step collection
with diagnostics per maze/seed, and inspect a rollout video including contact
and dead-end recovery. These are validation procedures, not benchmark claims.

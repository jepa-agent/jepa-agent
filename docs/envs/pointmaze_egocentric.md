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
collects independent train/validation seeds 0 and 42 for both mazes, sparse walls
by default; `WALL_STYLES="uniform sparse dense unique"` selects more appearances.

```bash
source env.sh
bin/ja submit -- bash scripts/collect_pointmaze_ego.sh
```

For an individual 20,000-raw-step collection (4,000 stored frames):

```bash
python scripts/collect_pointmaze.py --output "$DATASET_DIR/pointmaze_audit" \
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

The tensor layout is `states.pth`, `actions.pth`, `seq_lengths.pth`, and
`obses/episode_000.pth`. Each stored action is an outgoing block of five raw
`(thrust, turn)` pairs; the final endpoint is not stored. The collector generates,
executes and records each raw action in sequence. Existing destinations are
never overwritten.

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

Use `env=point_maze_ego dataset=point_maze_ego`, or the corresponding
`point_maze_medium_ego` groups. The packaged `train_point_maze_ego` and
`plan_point_maze_ego` examples reuse the temporal-straightening entry points:

```bash
python projects/temporal-straightening/train.py \
  --config-dir src/jepa_agent/configs --config-name train_point_maze_ego
python projects/temporal-straightening/plan.py \
  --config-dir src/jepa_agent/configs --config-name plan_point_maze_ego \
  ckpt_path=/path/to/checkpoint.pt
```

Override both dataset paths for any custom collection. The ego loader requires
manifests, validates train/validation compatibility and configured environment
options, and rejects illegal recorded actions. Planning additionally checks the
constructed simulator against the manifest. Appearance seeds may match across
splits; rollout seeds should differ.

Training uses model frameskip 1 because frames are stored five env steps apart.
Planning uses frameskip 5 with raw 2-D statistics, tiled into 10-D model blocks
in thrust/turn order. `ActionSpaceSpec` converts bounds through normalization.
CEM bounds all candidates before scoring, including its mean candidate and warm
starts. GD projects initialization, warm starts and every noisy update. Planners
without bounds retain their unconstrained behavior. The environment rejects
malformed/nonfinite actions and clips finite actions to its authoritative bounds.

The planning example uses `goal_H=50` raw env steps, planner horizon 50 and five
executed steps per replan. `min_goal_distance=6` filters recorded-pose pairs by
Euclidean distance at the fixed offset. Sampling attempts are bounded by
`max(1000, 100 * n_evals)`; the log reports accepted/attempted pairs and raises
when too few distinct pairs are found. It never lengthens the requested horizon.
Persist a sampled `task_spec.npz` to reuse identical tasks across planners.

Evaluation reports primary position success, `strict_position_success` at radius
0.5, heading error and `pose_success_30deg` (primary radius plus 30° heading).
`success_heading_tol` optionally makes heading part of primary success.
The sparse simulator reward uses the configurable position radius.

`python -m jepa_agent.evaluation.pointmaze_cost_geometry` accepts a Hydra run
config and uses its scale and radius. `MazeGrid` also accepts explicit
`maze_scale`, `offset`, and `agent_radius`; distances are physical units and
wall erosion prevents diagonal corner cutting. CLI overrides are `--maze-scale`,
`--coordinate-offset`, and `--agent-radius`.

## Videos and cluster checks

Render a raw-step rollout with ego view, top-down walls, heading/velocity arrows,
thrust/turn, speed and clearance:

```bash
MUJOCO_GL=egl python scripts/render_pointmaze_rollout.py \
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

Run the physics-only comparison without a renderer:

```bash
uv run python scripts/reflex_sweep.py --steps 20000 --seeds 0 1 > sweep.jsonl
```

It reports both mazes using uniform walls at maze scale 2: reversing drive,
drive with escape, forward-only mixture, reversing mixture, reversing mixture
with escape, and reflex reference. All variants emit diagnostics and parameters,
including action deciles and sampler shares; no renderer is created.
See [the measured comparison](pointmaze_drive_sweep.md).

## Goal-blind planning floors

Report both the `ReflexDrive` exploration floor and the uniform random-action
floor beside every world-model planning result, using the identical task poses,
success radius, and raw env-step budget. These tools do not provide benchmark
results. Given a planning run with its resolved config and saved tasks:

```bash
python -m jepa_agent.evaluation.pointmaze_baselines \
  --run outputs/plan --output outputs/plan/floors.json --per-task
```

The default reads `task_spec.npz` (`state_0`, `state_g`, JSON `meta`); use
`--task-spec PATH` for another saved suite. `--regenerate` instead uses the
planning config's independent `dataset.valid_data_path`, `n_rollout`, `goal_H`,
`frameskip`, `min_goal_distance`, `seed`, and `n_evals`. It shares the planner's
recorded-pose sampler, including rejection draws and duplicate filtering.
Use the resolved **planning** config, not a training config; `--config PATH`
overrides config discovery (`resolved_config.yaml`, then `.hydra/config.yaml`).
Regeneration reads CPU tensors and the validation manifest, without images or
models. Saved-task runs need no torch; optional `--manifest PATH/manifest.json`
validates the collection's dynamics against the planning env config and fills
missing kwargs. Otherwise the planning env config determines construction.

Each policy uses `--policy-seeds 0 1 2` by default on every task, independently
of the planner's per-task simulator reset seeds. A fresh action is selected on
every raw env step. Budget is `max_replans * agent.n_taken_env_steps`; a null
step count executes the planner horizon, falling back to `goal_H`. Model
frameskip groups actions; it does not multiply this budget. Each env step retains
the simulator's five physics substeps. Both floors always exhaust the budget.

Metrics include the reset pose (step 0) and every post-action pose: any-time
position success uses distance strictly below the configured radius; strict
success uses distance below 0.5 world units. Final success uses only the last
pose. Pose success additionally requires wrapped heading error at most 30° at
the same step, reported any-time and final. First success is the raw env-step
index (null on failure); its mean includes successful episodes only. Path length
sums consecutive XY displacement including the first action. Wall-contact share
is the fraction of post-action steps with solver particle/wall contact **or**
surface clearance at most 0.02, matching the driving diagnostics.

JSON includes each policy's task/episode counts, means across task-seed pairs,
and means for each policy seed; `--per-task` includes individual rows.
`--rollout-dir PATH` optionally exports every episode as states/actions NPZs
accepted by `scripts/render_pointmaze_rollout.py` with the matching `--manifest`.
Rendering is a separate opt-in operation; evaluation never creates a renderer.

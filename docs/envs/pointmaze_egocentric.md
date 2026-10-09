# Egocentric PointMaze

`PointMazeAgentEnv(view="egocentric")` mounts a horizontal camera on the particle.
The defaults are `ego_fovy=120` degrees and `ego_cam_height=0.3`; the square
224-pixel frame has the same horizontal and vertical field of view. The floor
has a checker repeat of one maze unit. Non-colliding wall extensions reach
z=1.4; original collision boxes remain unchanged. The particle's own marker and
the goal disc are hidden: the goal is supplied as a separate image.

The default `view="topdown", wall_style="uniform", action_mode="world"` keeps
main's XML, camera, vertical image flip, state width, sampling RNG and physics
path. Legacy top-down data and its reader are unchanged. Bitwise model, physics,
and rendering regression tests are included; the rendering gate must run on EGL.

## Appearance and state

`wall_style` accepts `uniform`, `sparse`, and `dense`. Sparse selects adjacent-to-free-space
wall cells without replacement, using `wall_seed=0` and distinct saturated hues.
`n_landmarks` defaults to four for U-maze and six otherwise; zero is valid, and
counts exceeding eligible cells fail. Dense colors every wall cell independently.
`landmarks` is a deprecated alias for dense. Appearance uses its own RNG and
never consumes reset or action draws.

World actions remain `(force_x, force_y)`, clipped to [-1, 1]. Heading is radians
counterclockwise from +x. After each raw environment step (five physics ticks),
velocity EMA updates with `heading_alpha=0.2`; heading is its `atan2`. Raw speeds
at or below 1e-6 retain both EMA and heading; an EMA norm at or below 1e-6 retains
heading. State/proprio is `[x, y, vx, vy, heading, heading_ema_vx, heading_ema_vy]`.
`info["heading"]` exposes the angle.

`action_mode="unicycle"` requires egocentric view. Actions are `(thrust, turn)`.
Once per raw environment step, before physics ticks, heading advances by
`turn * max_turn` and wraps to (-pi, pi]. `max_turn=pi/20` means 9 degrees per
raw step. Thrust acts along heading. `lateral_damping=0.5` removes half the lateral
velocity once per raw step; forward velocity is unchanged by that projection.
State/proprio is `[x, y, vx, vy, heading, cos_heading, sin_heading]`.

In either mode, `set_state(recorded_state)` and reset restore column 4 exactly.
Four-column states derive heading from velocity; five-column states supply
heading explicitly. World-mode seven-column states restore EMA too. Optional
`with_target=true` appends target xy in columns 7–8. The two-argument
`set_state(qpos, qvel)` retains heading.

`agent_radius=None` resolves to the legacy 0.1. Nonlegacy radii require egocentric
view, preserve legacy particle mass, and repair sampled starts/goals/targets
until sphere-to-wall clearance is at least radius + 0.01. Explicit states are
restored as supplied. `ego_cam_back` displaces the camera backwards along heading
and must satisfy `0 <= ego_cam_back < agent_radius`. The `r25` recipes use radius
0.25 and camera offset 0.2. Legacy radii consume no extra random draws.

## Collection

With the package and `envs-maze` extra installed, collect independent training
and validation trajectories on a machine providing EGL:

```bash
export DATASET_DIR=/absolute/path/to/datasets
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for seed in 0 42; do
  suffix=fs5_N1_T5000
  if [ "$seed" = 42 ]; then suffix=val_fs5_T5000; fi
  python scripts/collect_pointmaze.py \
    --output "$DATASET_DIR/point_maze/umaze_ego_uni_sparse_r25_yolo_$suffix" \
    --maze u_maze --view egocentric --action-mode unicycle \
    --wall-style sparse --wall-seed 0 --n-landmarks 4 \
    --agent-radius 0.25 --ego-cam-back 0.2 \
    --ego-fovy 120 --ego-cam-height 0.3 \
    --seed "$seed" --frames 5000 --frameskip 5 --render-size 224
done
```

`--exploration iid` is the default: every raw action is uniform in [-1,1]^2.
For unicycle collection, `--exploration drive` holds thrust/turn for one stored
step. Thrust magnitude is uniform in [0.3,1.0], with forward probability
`--drive-forward-prob 0.65`. Turn follows a clipped AR(1) process controlled by
`--drive-turn-smooth 0.85`, `--drive-turn-noise 0.23`, and `--drive-turn-max 0.5`.
`--max-turn` and `--lateral-damping` control the environment in both exploration
modes. Drive settings and all camera, radius, appearance, action/state schema,
seed and cadence settings are recorded in `manifest.json`.

The tensor layout is `states.pth` (1×T×7), `actions.pth` (1×T×10),
`seq_lengths.pth`, and `obses/episode_000.pth` (T×H×W×3 uint8). Each outgoing
action block contains five raw 2-D actions. The final block executes but its
endpoint is not stored. The destination is reserved exclusively before
rendering; existing directories are never overwritten, including incomplete
collections. Choose a fresh destination after a failed collection.

`projects/yolo-jepa/sbatch/collect_pointmaze_ego.sh` collects both mazes, all three
wall styles, both action modes, and independent seeds 0/42. It skips existing
destinations. `VERSIONS=v1` selects radius 0.1, `VERSIONS=v2` selects r25, and the
default selects both (48 directories). Supply `DATASET_DIR` as an absolute path;
provide scheduler-specific options at submission time. No site is hardcoded.

## Training and planning

There are 24 training recipes and 24 matching planning recipes:
`pointmaze_{umaze,medium}_ego[_uni][_uniform|_dense][_r25]`, with `plan_` prepended
for planning. No wall suffix means sparse. Each recipe records matching
collection and environment settings. These are adapted to main's stop-gradient
latent objective and existing trainer; experimental method groups, variance-floor
options, probes, step budgets, samplers and latent-spectrum logging are absent.
Training uses the configured epoch budget (`training.epochs`), not the source
experiment's 50,000-step stopping rule.

```bash
python projects/yolo-jepa/train.py --config-name pointmaze_umaze_ego_uni_r25 \
  model/proprio_encoder=none training.seed=0 training.epochs=100
python projects/yolo-jepa/plan.py --config-name plan_pointmaze_umaze_ego_uni_r25 \
  ckpt_path=/absolute/path/to/checkpoints/model_latest.pt \
  seed=100 n_evals=50 goal_H=50 planner.horizon_env_steps=50
```

Omit `model/proprio_encoder=none` to retain proprio; it contains privileged
position and heading. Use absolute dataset/checkpoint paths because Hydra
changes working directory. The training entry point saves `resolved_config.yaml`
for the geometry diagnostic. For custom collection dynamics, pass matching
`+env.kwargs.max_turn=VALUE +env.kwargs.lateral_damping=VALUE` during training and
planning; camera/appearance/radius settings must match too.

The egocentric loader adds independent `valid_data_path` support and memory maps
episode frames without changing the top-down reader. Raw actions are required.
Training frameskip is 1: the data already packs five raw actions. Planning uses
frameskip 5 with raw action width 2. `pointmaze_recorded` samples recorded
validation segments and renders the endpoint at its recorded position **and
heading**, preserving packed ground-truth actions. A 50-step goal offset is ten
stored transitions. Goal-distance filtering is not included.

`success_heading_tol=None` retains xy success at distance strictly below 0.5.
A finite nonnegative tolerance (radians) additionally requires wrapped heading
error at or below that tolerance. For example, add
`+env.kwargs.success_heading_tol=0.5235987755982988` for 30 degrees (r25 unicycle
planning configs already contain the key, so omit `+` there).
Egocentric reports always include `final_eval/mean_position_success`,
`final_eval/mean_pose_success_30deg`, and `final_eval/mean_heading_error`, plus
corresponding `median_*` values. These describe final executed states, including
batched no-op steps after first success. Existing sticky success and ordinary
metric attribution retain main's behavior. Simulator rewards stay position-only.

## Geometry diagnostic

```bash
python projects/yolo-jepa/pointmaze_cost_geometry.py \
  --run /absolute/path/to/training/run --layout u_maze --device cpu \
  --frames-per-episode 2048 --output /absolute/path/to/geometry.json
```

`--layout` overrides the run's layout. The diagnostic samples held-out tensor
frames without full episode decoding. Its grid shortest paths use an
8-connected weighted search (Dijkstra; the diagonal-aware analogue of BFS),
with no diagonal corner cuts. Configured radii erode free space by exact
sphere-to-wall-box distance. Missing radius preserves the historical point grid;
explicit null uses radius 0.1. It reports geodesic/Euclidean Spearman, partial
Spearman controlling Euclidean distance, goal ranking, kNN overlap, and wall
crossing (Euclidean <1, geodesic >2). Undefined subsets are null.

Heading readout predicts sin/cos from visual latents, alongside xy readout.
Episode-held-out or gapped chronological splits prevent adjacent-frame leakage.
The fitted subspaces' held-out latent variance fractions may overlap. Normalized
proprio requires exact training statistics via `--proprio-stats`; otherwise
proprio cost is skipped. Only required numerical/encoding helpers were extracted
into `jepa_agent.evaluation.pointmaze_geometry`; no Cube diagnostic is required.

## Full gate on a MuJoCo/EGL machine

From the checkout root, install the locked dependencies and require EGL to work
before pytest (renderer tests otherwise skip when GL is unavailable):

```bash
uv sync --frozen --extra envs-maze --extra train --extra eval
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run python -c 'import mujoco; r = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), height=32, width=32); r.close()'
uv run pytest -q \
  tests/envs/test_pointmaze.py tests/envs/test_pointmaze_ego.py \
  tests/envs/test_pointmaze_success.py \
  tests/data/test_point_maze_dataset.py tests/data/test_pointmaze_ego_loader.py \
  tests/data/test_pointmaze_ego_collection.py \
  tests/projects/test_pointmaze_ego_configs.py \
  tests/projects/test_pointmaze_collection_script.py \
  tests/projects/test_pointmaze_cost_geometry.py \
  tests/planning/test_tasks.py tests/planning/test_report.py tests/planning/test_session.py
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv lock --check
uv run pre-commit run --all-files
```

No rendered datasets, training runs, planning results, or benchmark parity claims
are produced by the port. Laptop validation is limited to compilation, Ruff,
and explicitly selected quick pure-CPU tests; simulator/data gates remain pending.

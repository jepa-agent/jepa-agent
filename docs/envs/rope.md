# Rope manipulation (Isaac Lab 3.0, Newton)

A Franka FR3 pushes a planar rope across a table, one push per action. The
simulation runs in Isaac Lab 3.0 with the Newton MuJoCo-Warp solver and Newton's
Warp renderer, and needs neither Isaac Sim nor OVRTX. The env classes live in
`jepa_agent.envs.isaaclab.rope`. Simulator imports are lazy, so construction,
sampling from stored states and evaluation need only NumPy.

## Interface

| | |
|---|---|
| registry name | `isaaclab_rope` (config `env=isaaclab_rope`) |
| requires | `jepa-agent[envs-isaaclab]` on Python 3.12, and CUDA. Cannot be installed alongside `envs-metaworld`, because their MuJoCo pins conflict |
| state | float32 `(rope_segments * 7,)`, the segment poses `(px, py, pz, qx, qy, qz, qw)`; 84 values by default |
| action | one push, as metric XY endpoints `[x_start, y_start, x_end, y_end]` |
| observation | `visual` uint8 HWC RGB, 224×224 by default; `proprio` = `zeros(1)` |
| constructor knobs | `image_size`, `device`, `settle_frames_on_reset` (default 0), `start_settle_frames` (default 60), and any `RopeSceneConfig` field |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 `train/` and `val/` splits; see [Dataset](#dataset) |
| vectorization | the native batch `RopeVectorAgentEnv(num_envs=N)`; see [Batched worlds](#batched-worlds) |

`RopeAgentEnv` in `jepa_agent.envs.isaaclab.rope.wrapper` is the scalar env.
Simulation needs Python 3.12, because Isaac Lab 3.0 does not support 3.13 or
newer. On newer Python, `envs-isaaclab` installs without Isaac Lab, and the
state and evaluation utilities still work. The first simulation downloads the
Franka URDF and compiles Warp kernels.

```bash
uv sync --python 3.12 --extra envs-isaaclab
uv run --no-sync python scripts/render_rope_rollout.py --seed 3 --pushes 8
```

## Simulation

Units are metres, and the frame is z-up.

### Scene and camera

The 0.50 × 0.78 m table is centered at `(0.52, 0)`, with its top at z = 0 and
legs down to a floor 0.75 m below. A separate pedestal holds the robot.
`table_center`, `table_size` and `table_edge_margin` set the geometry, the
action bounds and the start and goal placement. The default 5 cm inset gives
the reachable push workspace x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34], and push
endpoints are clipped to it. The table edges are not walls, so a push can move
the rope out of the workspace, and falling off the table is not modeled.

Collection, planning and evaluation share one fixed camera from
`RopeSceneConfig`: eye `(0.95, -0.50, 0.85)`, target `(0.52, -0.04, -0.25)`,
vertical FOV 56°. It keeps the whole table, its legs, the push tool and the
robot's shadows in view. A directional key light and ambient fill cast the
shadows, and `enable_shadows=False` turns them off. The 448×448 scene preview
uses the same framing unless you set the `scene_camera_*` fields.

Datasets and checkpoints made with another camera, table or rope model are a
different RGB domain. Regenerate the data and retrain rather than reuse them.

### Rope model

The rope is 12 capsule links over 0.26 m. Its root is constrained to x, y and
yaw, and 11 vertical hinges join the links, 14 degrees of freedom in all. It
shares the arm's MuJoCo-Warp solver and cannot lift or twist out of the table
plane. The hinges have bend stiffness 0.003, damping 0.001 and a 0.7 rad
limit. Their springs pull the rope toward straight, so it relaxes slowly after
a push and keeps creeping after it settles.

### Push primitive and reset

Each action runs one push primitive.

```text
# sketch of IsaacLabScene.push in jepa_agent/envs/isaaclab/scene.py, for one world
hover, low = 0.12, 0.005                   # hover_height, push_height above the table
path = [tip,
        (x_start, y_start, hover),         # approach above the start point
        (x_start, y_start, low),           # descend
        (x_end, y_end, low),               # sweep to the endpoint
        (x_end, y_end, hover),             # retract
        home]                              # return home
targets = one point per frame (60 fps) along path, moving at eef_speed
          within 0.06 m of the rope (contact_gate) and at travel_speed elsewhere
the wrist yaws along the push, and turns back to its home yaw on the return
step through targets, then settle for settle_frames (60) with the arm at home
```

Both speeds are 0.25 m/s by default. A faster travel speed can outrun the arm's
controller and cause a hard impact.

The arm returns home before each observation, so a leftover arm pose never
encodes the previous push. This is why `proprio` is a placeholder.

Reset writes a stored state back exactly.

```python
# RopeAgentEnv.reset in jepa_agent/envs/isaaclab/rope/wrapper.py; scene.reset homes the
# arm, writes the rope poses exactly, zeroes velocities and clears the solver's cached step
self.scene.reset(np.asarray(state, dtype=np.float32)[None])
self.scene.settle(self.settle_frames_on_reset)   # 0 by default
return self._obs(), self.scene.rope_state()[0]
```

A sampled start settles for `start_settle_frames`, but a restored state is not
settled by default, to keep its recorded poses. Set `settle_frames_on_reset` for
a hand-built state that has not been simulated. GPU contact results are not
bitwise repeatable, so compare trajectories with measured tolerances.
Non-finite results raise rather than entering a dataset.

### Batched worlds

`RopeVectorAgentEnv` simulates N collision-isolated Newton worlds in one Isaac
Lab context. The worlds share local coordinates without spatial offsets, and
the tiled renderer separates them. `step` takes actions of shape `(N, T, 4)`
and returns observations and states with leading `(N, T)` axes.
`render_obs=False` skips camera construction and returns `(N, 0, 0, 3)` visual
arrays.

Isaac Lab allows one live simulation context per process. Use a native batch
for concurrent worlds, or separate processes for independent scenes, and call
`close()` before building another live scene. The packaged planning config
selects `RopeVectorAgentEnv`. It needs `agent.per_sample=false`, because the
per-sample adaptation protocol requires independent scalar scenes.

A batch waits for its longest push. Each world's state is captured at the end
of its own push and settle, and restored at the batch boundary, so the wait
does not change any world's transition.

### Throughput

These are median rates on one RTX 5090 with Python 3.12, Isaac Lab 3.0.0,
default physics and 224×224 observations. Each world ran one warmup push and
then three timed repeats of the same push from its restored start, with seeds
`range(num_envs)`. Timing covers the whole primitive and its observation, but
not reset or compilation.

| Worlds | Images enabled (env-pushes/s) | Images disabled (env-pushes/s) |
|---|---|---|
| 1 | 0.75 | 0.80 |
| 4 | 2.62 | 2.65 |
| 16 | 7.49 | 7.59 |

Warmed observation renders took about 0.4, 1.0 and 3.2 ms per batch at 1, 4
and 16 worlds. Three repeats are a smoke test, not a benchmark, and the small
images-on and images-off reversal at four worlds is timing noise. When you
measure throughput, warm up first and record the batch size, the device and
whether rendering is on.

## Success criterion

```text
chamfer_distance(goal_positions, state_positions) < 0.02 m
```

Chamfer distance is the sum of the mean nearest-neighbour distances in both
directions, over the segment positions. The threshold, `SUCCESS_CHAMFER_M` in
`jepa_agent.envs.isaaclab.rope.state`, is a science constant pinned by
`tests/envs/test_rope.py::TestSuccessCriterion`. Change the two together, with
a CHANGELOG entry.

## Goals

A random start is a straight rope at a random yaw and position, settled on the
table. A goal rigidly rotates and shifts the start rope.

```text
# sketch of RopeAgentEnv.sample_random_start_state and sample_random_goal_state
box = the push workspace less a 0.05 m margin   # ROPE_PLACEMENT_MARGIN
start = the straight build-pose rope, yawed by uniform(0, π) about its centroid
        and moved to a uniform centre that keeps the whole rope inside box
start = the rope after settling for start_settle_frames (60)
goal = transform_state(start, yaw=uniform(0, π/2), delta=uniform(−0.13, 0.13, size=2))
goal = goal slid back inside box, if it left it   # never simulated
```

Goals are separate state and image targets and are never drawn into the
observation.

The action sampler aims every push through the rope.

```python
# sample_push_action in jepa_agent/envs/isaaclab/rope/state.py, without the
# degenerate-case check and the fallback for a rope that fills the workspace
for _ in range(int(max_tries)):                                   # 1,000
    start = rng.uniform(low, high)                                # anywhere in the workspace
    if np.linalg.norm(cloud - start, axis=1).min() <= clearance:  # 0.035 m
        continue
    aim = cloud[rng.integers(len(cloud))]                         # a random rope segment
    direction = aim - start
    norm = float(np.linalg.norm(direction))
    end = aim + (direction / norm) * overshoot                    # 0.13 m past it
    if np.all(end >= low) and np.all(end <= high):
        return np.concatenate([start, end]).astype(np.float32)
```

## Dataset

`scripts/collect_isaaclab_rope.py` drives the registered env and writes LeRobot
v3.0 `train/` and `val/` splits with a seeded 90/10 split. The default 32
episodes give 29 train and 3 validation episodes. Each split's metadata records
the episode seeds, runtime versions, source hashes and scene settings.

```bash
uv sync --python 3.12 --extra envs-isaaclab --extra train
uv run python scripts/collect_isaaclab_rope.py \
  --out "$DATASET_DIR/isaaclab_rope" --episodes 32 --pushes 20 --seed 42
bin/ja data verify "$DATASET_DIR/isaaclab_rope"
```

From an installed wheel, the entry point is
`python -m jepa_agent.data.envs.isaaclab_rope_collect`. `--num-envs N` batches
N worlds in one Newton model, for example `--episodes 1000 --num-envs 64`, and
discards the padding of an incomplete batch.

Each row holds a 224×224 RGB frame, the rope state and the outgoing push. Twenty
pushes give 21 rows, the last with a zero action that is not executed. Rewards
are zero, and timestamps count pushes at 1 FPS, not simulated time. The loader
expects the default 12-segment rope: state 84, action 4, proprio 1.

The collector refuses an output whose staging siblings (`.<name>.raw`,
`.<name>.converting` or the `.<name>.collecting` claim) exist. An interrupted
run leaves them for inspection, so choose a fresh output or remove them once no
collector is running. If a run stops after conversion but before the checksums,
run `bin/ja data checksum "$DATASET_DIR/isaaclab_rope"` and verify again.

## Usage

### Training

Train with one push per model step, overriding the base config's
`frameskip=5`:

```bash
uv run python projects/adajepa/train.py \
  dataset=isaaclab_rope env=isaaclab_rope frameskip=1
```

Set `DATASET_DIR` or override `dataset.data_path`. Episodes of 21 rows meet the
default open-loop validation requirement at `frameskip=1`, while `frameskip=5`
needs 26 rows.

### Scene preview

```bash
python scripts/render_rope_rollout.py --environment-preview --seed 0 --pushes 4 \
  --render-every 4 --out outputs/rope/scene-preview.mp4
```

The preview writes the scene and observation videos, a reset-frame poster, and
a JSON file with the camera settings, states and actions.

## Provenance

The task, goal construction, Chamfer metric and action sampler follow DINO-WM's
`env/deformable_env` (MIT). The FR3 gains, tool geometry, IK and contact
parameters follow Newton's Franka cable examples (Apache-2.0, The Newton
Developers). The runtime uses Isaac Lab 3.0's native Newton backend and
renderer.

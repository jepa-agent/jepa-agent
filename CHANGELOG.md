# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

No version has been released yet. If you work from an earlier checkout, the
Changed and Removed groups list what breaks your configs, data, checkpoints or
results.

### Added

- **Reversible PointMaze collection tools**: egocentric unicycle controls and
  planner bounds default to signed thrust. Drive restores forward-biased
  reversals, with optional clearance-released, capped escape and configurable
  drive/reflex segment mixtures. Physics-only sweeps report contact, stalls,
  moving-step reverse share, action deciles and sampler shares.

- **Goal-blind PointMaze planning floors**: module CLI for reflex and uniform
  random policies on saved or exactly regenerated recorded-pose tasks, with
  multiple policy seeds, any-time/final position and pose metrics, and optional
  per-task records and renderer-compatible trajectory exports.

- **Egocentric PointMaze driving toolkit**: first-person unicycle defaults with
  reversible thrust, radius 0.25, camera setback 0.10, native wall friction,
  gear 200, damping 20, a pi/10 turn limit per raw step and a per-tick Euclidean
  speed cap of 10. Shared ego
  configurations use maze scale 2 and success radius 1; top-down defaults are
  preserved. Walls, extensions, decals and samplers share scaled coordinates.
  Sequential `reflex_drive` collection combines randomized local avoidance,
  reflected Student-t noise and uniform action bursts (initiation probability
  0.01). Deterministic latched recovery, bounded pauses and outward overlap rays
  prevent no-burst wall stalls; a physics-only sweep reports stall duration and
  share alongside contact and coverage. Manifests include all
  driving parameters, bounds and raw-step diagnostics. Ego loaders validate
  dataset/environment compatibility and pass bounds to CEM/GD. Recorded goals
  support minimum Euclidean distance; evaluation includes strict position and
  heading metrics. Includes shared train/plan examples, a scale-aware geometry
  probe, deterministic wall styles and a dataset/planning rollout video tool.

- **`ja model`** (issue #84): publish and fetch exported models on the Hub.
  `ja model export <checkpoint> <out_dir>` (the existing `export_weights`;
  on a cluster it runs in a job — `bin/ja submit -- python -m
  jepa_agent.models.export ...`, the command `ja model export` itself names
  when it refuses on a login node) writes the export; `ja model push
  <out_dir> --name <name> --license <spdx>` copies the export into a staging
  directory only that push owns, verifies that copy, and uploads
  `model.safetensors`, the `config.json` it rebuilds and a card generated
  from that — exactly those three files, so a re-export running meanwhile
  cannot put files from two exports in one repo, and neither can two
  pushes of one export — to the model repo
  `agentic-learning-ai-lab/jepa-agent-<name>` (private by default, like a
  dataset push; the name follows `<env>-<encoder>-<arm>`, the license is
  required and must be one of the Hub's license ids, and an
  encoder built on DINOv2 gets the DINOv2 Apache-2.0 credit in its card).
  Nothing uploaded names a local filesystem path: the published
  `config.json` is rebuilt from explicitly listed fields only — the model
  config, the dims, the digest map, the format version and the provenance
  (env, epoch, frameskip, git commit, dataset as a Hub repo and commit or a
  local dataset's basename, package version) — each validated, so a value
  that is not a plain token (a path, wherever it lives, or Markdown
  structure the card would quote) refuses the push; a dataset that was
  local is published as its last path component alone, and a final scan for
  path-looking words backs the validation up. The fields are also validated
  by what they hold — the recorded version must parse as a PEP 440 version,
  an encoder's backbone name must be a Python identifier (like
  `dinov2_vits14`), a hydra `_target_` a dotted class path inside the
  `jepa_agent` package, and a results
  table's metric names `final_eval/<name>` only, quoted in the card as
  inline code — and that final scan also refuses credential shapes
  (Hugging Face, OpenAI-style, GitHub and AWS tokens, PEM key blocks, and
  high-entropy strings that are not the digests the config records), so a
  secret planted in a model-config field never publishes. `config.json`
  now records a `sha256` map of the export's own files, which `push`
  verifies before uploading and
  `ja model fetch <name>[@<rev>]` — and `load_jepa_wm` on an
  `hf://<org>/<name>[@<rev>]` model path — after resolving; a local export
  directory is checked too when its config records the map (an export from
  before the map existed loads without one). What a config may build is
  checked the same way on both sides: before anything is built from an
  export, the model node is validated (`hub.check_model_config`, the one
  check push and load share) — every `_target_` must be a class inside the
  `jepa_agent` package and no string may carry a hydra interpolation or
  resolver (`${...}`) — because the sha256 map covers the weights, not the
  config, and what the config names is instantiated; a `.pt` checkpoint is
  a file only our trainer writes and loads without the check. A
  `ja bench table --format json` output passed with `--results` is quoted
  in the card only after its checkpoint identity names these weights. A
  bench spec's `checkpoint.path` may be such an `hf://` path: it is pinned
  to its immutable commit at submit like a dataset, with the spec's
  `checkpoint.sha256` naming `model.safetensors` and the manifest, the
  task's provenance and the record carrying the model's repo and commit.
  Checkpoints now also record the `env` they trained on, which the card
  states.
- Inverse dynamics predicts actions from consecutive online latents, with an
  optional loss recipe that adds its head and optimizer group.
- `training.max_steps` caps JEPA optimizer steps, shortens the LR horizon, and resumes partial epochs.
- JEPA checkpoints record completed optimizer steps, and a mid-epoch checkpoint resumes at its next batch. `save_every_x_iterations` and `log_every_x_iterations` count completed steps across epochs, so intervals longer than an epoch fire, with their mid-epoch validation probe; logged `global_step` is the number of completed steps, one more than older runs logged for the same step. A resume skips the done batches without loading them.

- PointMaze leveled evaluation tasks: fixed start/goal sets for U-maze (easy,
  hard) and Medium (easy, hard, long) by geodesic distance band, on the Hub as
  `agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval`, with the
  generator `scripts/pointmaze_leveled_tasks.py` (#113).
- `task_source=file` reads a task file from a dataset repo with
  `task_spec_path=hf://<org>/<name>[@<revision>]/<file>` (`resolve_hub_file`).
- `scripts/convert_upstream_checkpoint.py` turns a run of the upstream
  temporal-straightening code into a jepa-agent checkpoint, for the four
  encoders of its Table 1.

#### Environments

- `jepa_agent.make(name, ...)` returns a gymnasium view of any environment,
  `GymEnv`: `reset(seed)` samples a task and returns the first frame with the
  goal frame in `info["goal"]`, `step(action)` runs one env action and returns
  the gymnasium five-tuple, with success as the reward and the per-step
  verdict as `terminated`. `tasks=` takes the env's random tasks (the default),
  a list of `Task` rows (a planning run's `TaskSpec.rows()`), or `None` for
  free play; `max_env_steps=` truncates after that many env actions, and
  `env.world` is the `AgentEnv`. `make`,
  `GymEnv`, `Task`, `AgentEnv`, `EvalResult` and `register_env` are reachable
  from `import jepa_agent`, which still needs neither torch nor gymnasium;
  the `envs-tworoom` extra now installs gymnasium for it (#112).
- PushT and PushObj (`env=pusht`, `env=pushobj`) are available with shape and
  visual shifts in the `envs-pusht` extra, also as the gymnasium ids
  `jepa_agent/PushT-v1` and `jepa_agent/PushObj-v1` (the `GymEnv` view).
- Image corruption (blur, salt-and-pepper, darken) can be applied to any
  environment with the plan-level `corruption:` key.
- The DINO-WM two-room environment is available in the `envs-tworoom` extra,
  with the wall and door position as layout shifts.
- The D4RL point maze is available in the `envs-maze` extra, rebuilt on current
  MuJoCo without `mujoco_py`, `d4rl` or `gym`.
- DM Control `reacher/hard`, `cartpole/swingup` and `ball_in_cup/catch` are
  available as visual goal-reaching tasks in the `envs-dmc` extra, with
  `scripts/collect_dmc.py` to collect data.
- Eight mmbench2 ManiSkill tasks are available as evaluation environments in the
  `envs-maniskill` extra, with their two deviations listed in
  `docs/envs/maniskill.md`.
- Five OGBench point mazes and the OGBench single-cube task are available in the
  `envs-ogbench` extra, with the cube rendered as in LeWM's dataset.
- All 50 Meta-World MT50 tasks are available as `metaworld_<slug>` in the
  `envs-metaworld` extra, scored by Meta-World's own success flag.
- A Franka arm pushing a planar rope in Isaac Lab (`env=isaaclab_rope`) is
  available in the `envs-isaaclab` extra, with Newton physics and batched worlds,
  described in `docs/envs/rope.md`.
- `scripts/render_rope_rollout.py` renders a random-push rope rollout to mp4.
- Environments can now report a distance to the goal, and the `dset` and
  `random_action` task sources can use it to skip tasks that start too close to
  their goal (`min_start_measures`, `min_mean_measures`).

#### Data

- Datasets now use the LeRobot v3.0 format, with one dataset per split, and
  `ja data convert` converts older collections (#114). On a cluster login
  node it prints the `ja submit` command to run it as a job instead.
- Every dataset config's `data_path` now accepts `hf://<org>/<name>@<revision>`,
  and the run logs the commit it resolved to.
- `ja data fetch <name>` downloads a published collection into `$DATASET_DIR`
  and verifies its checksums, and `push` publishes one.
- Converters turn the raw mmbench2 ManiSkill and OGBench collections and LeWM's
  OGBench cube data into LeRobot datasets, and the `plan_ogbench_cube_lewm`
  preset evaluates on the cube data.
- `scripts/pusht_segment_stats.py` reports how often the agent touches the block
  and how far the block moves in PushT dataset segments, summarized in
  `docs/envs/pusht.md` (#19).

#### Models and training

- The JEPA world model is built from a swappable encoder, predictor, readout
  heads and a weighted sum of loss terms, described in
  `docs/design/world-model.md` and `docs/design/objectives.md`.
- The LeJEPA SIGReg regularizer (arXiv:2511.08544) is available as a loss term,
  `+model/loss@model.objective.losses.sigreg=sigreg`.
- LeWM (Maes et al., arXiv:2603.19312) is available as `model=lewm` with its
  training recipe `training=lewm`, in `projects/lewm` (#116).
- Training now supports per-group weight decay, gradient clipping
  (`training.grad_clip`) and a learning-rate schedule (`training.lr_schedule`)
  (#116).
- TD-MPC2 (Hansen et al., ICLR 2024) is available as a second world-model
  family, trained offline on the same datasets and planned with
  `planner=mppi`, in `projects/tdmpc2`.
- A decoder probe can now be trained on any frozen checkpoint with
  `jepa_agent.training.train_decoder`, to render what the model imagines.
- Training runs on several GPUs through `accelerate launch`, and resumed runs
  continue from their checkpoint.
- `training.export_weights: true` writes a finished run's model as
  `model.safetensors` and `config.json`, and
  `python -m jepa_agent.models.export` exports an existing checkpoint.
- Image-quality metrics (l1, mse, psnr, ssim, lpips) are available in the
  `eval` extra.
- Training now writes its metrics to `metrics.train.jsonl` in the run directory,
  so a run without W&B still has them.

#### Planning and agents

- Planning evaluation runs GD and CEM planners, open-loop or in closed loop with
  replanning, against the `last`, `all` or `staged` objectives.
- AdaJEPA test-time adaptation (`agent=adajepa`) finetunes the world model
  during planning from a replay buffer.
- `task_source: dset_final` plans from a dataset episode's first frame toward its
  last frame.
- `save_latents: false` skips the per-eval latent dump, which saves encoder time
  in large sweeps.
- `raw_action_low` and `raw_action_high` bound planned actions in the env's own
  action units.
- `precision: bf16` or `bf16-full` speeds up GD and CEM planning on CUDA, and
  `compile: true` compiles the predictor.

#### Projects and benchmarks

- `projects/adajepa` and `projects/temporal-straightening` hold the entry points
  and paper configs for those two papers.
- `ja bench` runs pinned planning benchmark suites over several seeds and
  builds tables of their results, as described in `docs/cluster.md` (#76).
- `benchmarks/v0.1/` holds the v0.1 suites for point maze, two-room and PushT
  under GD, MPC and CEM, plus MPC suites for LeWM (#116).

#### Hub models

- `ja model push` publishes an exported model to the Hub, privately by default,
  and `ja model fetch` or an `hf://` model path loads one back (#84).
- `ja model push --results` adds a `ja bench table` result to the model card
  only if it measured the same weights (#84).
- `ja model push --training-data` names the Hub dataset a model trained on in
  its card.
- Exported models are checked against their recorded sha256 digests when they
  are pushed or loaded (#84).

#### Cluster and tooling

- `bin/ja` is one command for submitting jobs, fetching data and models, running
  benchmarks and checking the setup with `ja doctor`.
- `ja submit` runs a job, a sweep or a file of commands on Slurm, and prepares
  the venv and container image first when they are out of date, as described in
  `docs/cluster.md`.
- The cluster container image `ghcr.io/agentic-learning-ai-lab/jepa-agent-base`
  is published in `cuda13.0` and `cuda12.8` variants.
- The documentation site is built with MkDocs.
- CI now installs the built wheel in a clean environment and runs a smoke test,
  and a nightly job runs the slow test tier (#66).
- `scripts/check_pr_message.py` checks a PR message against the format in
  CONTRIBUTING.md.
- `RELEASING.md` describes versioning and how a release is cut.

### Changed

- DM Control envs name their action bounds `action_low` and `action_high`
  (formerly `action_min` and `action_max`), as the rope env does.
- Migrate rope simulation to Isaac Lab 3.0's kit-less Newton backend and lightweight
  renderer. Rename the extra to `envs-isaaclab`, package to `envs/isaaclab`, and
  registry/config to `isaaclab_rope`; retain only the planar MuJoCo chain model.
  Planning uses a native batch with per-world completion snapshots, so longer
  neighbouring pushes do not add relaxation time; `agent.per_sample=true` is
  unsupported. Unsupported Python versions fail with a Python 3.12 requirement
  before importing the simulator; pure rope evaluation remains available.

- `task_source=file` now plans at the run's `goal_H` instead of the task file's,
  so one task file serves every horizon.
- `TaskSpec.save` writes a compressed `.npz` (goal frames shrink about 40×);
  `np.load` reads the old files unchanged.
#### Data

- Loaders read only LeRobot v3.0 collections, so you must convert old data with
  `ja data convert` (#114).
- Loaders now use the splits stored in the dataset instead of re-splitting it,
  and ManiSkill and OGBench configs name theirs in `train_splits` and
  `val_splits` (#114).
- DMC data now lives at `$DATASET_DIR/dmc_<task>`, and the Cube config reads
  `$DATASET_DIR/cube_single_expert` (#114).
- The v0.1 suites now pin the converted Hub datasets, and the U-maze suites read
  DINO-WM's point maze (#114).
- The v0.1 suites load their checkpoints from Hub model repos pinned to a
  commit, instead of a cluster path.
- ManiSkill dataset configs need an explicit `data_path`.
- OGBench cube models now train on the arm's proprioception.

#### Planning and evaluation

- Success is now judged at the end of each executed block, as in DINO-WM, so
  success rates with frameskip above 1 are not comparable with the old
  per-step rule, which `success_check: every_env_step` keeps.
- Closed-loop planning is now configured with the `agent` group
  (`agent=planner` or `agent=adajepa`) and `max_replans`, with `max_replans: 1`
  for open loop.
- Adaptation settings moved from `planner.adapt.*` to `agent.adapt.*`.
- `planner.horizon` is now `planner.horizon_env_steps`, and
  `planner.n_taken_actions` is now `agent.n_taken_env_steps`.
- The config keys `goal_source` and `goal_file_path` are now `task_source` and
  `task_spec_path`, and old `plan_targets.pkl` task files no longer load.
- Open-loop runs now always use their full `opt_steps`, because the per-step env
  evaluation that could stop them early is gone.
- Closed-loop planning no longer plans for episodes that have already succeeded,
  so batched runs get faster as episodes finish.
- Videos and plots now stop at the frame where the goal is reached, and
  `env_steps_to_success` records that step.
- Batched runs now write each replan's success to disk and W&B as soon as it
  finishes, so an interrupted run still shows its progress.
- Environment settings such as PushT's `shape` are now set in the env config,
  and an unknown setting is an error.
- Rendering on GPU nodes now uses `MUJOCO_GL=egl` in the cluster template,
  because `osmesa` is about 200x slower.

#### Models and training

- World-model configs changed shape, with losses as named terms under
  `model.objective.losses` and readouts under `model.heads`, and older saved
  configs and checkpoints still load.
- W&B loss metrics are now named after the loss terms.
- The temporal-straightening encoders are now selected with
  `model/encoder=dino_channel` or `dino_global`.
- Optimizer groups are now set in `training.optimizers`, and the `head_lr` and
  `objective_lr` options are gone.
- `train_encoder: false` now freezes only the visual encoder.
- The JEPA model config is now `model=jepa_wm`, and Python code loads a
  checkpoint with `load_jepa_wm` or `load_model`.
- In code, `encode(obs)` no longer takes actions and `rollout` returns latents.
- Predictor attention now uses a fused kernel, so training with attention
  dropout follows a different random sequence, while planning results and
  checkpoints are unchanged.
- Hydra run directories now include the Slurm job id.

#### Cluster and tooling

- The launchers moved from `scripts/torch/` to `scripts/slurm/`.
- The cluster template now keeps every cache and the container's home on
  scratch, and `submit` refuses paths under `$HOME`.
- Remove `APPTAINER_TMPDIR` from an existing `env.sh`, because image pulls must
  unpack on node-local disk.
- The container image is public, so pulling it needs no login.
- Sweep and command-file arrays no longer run at most 16 tasks at a time, and
  `--max-parallel N` sets a cap when you need one.
- `ja model push` now works on an export in a read-only folder.
- `ja bench run` now checks a Hub checkpoint's digest before submitting, and
  refuses a gated or missing model.
- `envs-metaworld` and `envs-isaaclab` can't be installed together, so
  `uv sync --all-extras` must leave one out, and `all` includes neither.

### Deprecated

- The gymnasium ids `jepa_agent/PushT-v0` and `jepa_agent/PushObj-v0`, which
  expose the raw PushT sim with its own reward and no goal. They stay
  registered for now; gymnasium warns on use and points at `-v1`.

### Removed

- The old per-episode dataset formats and their options `split_ratio`,
  `split_mode`, `use_preprocessed` and `use_frame_files` are removed (#114).
- The Meta-World collector's `--val_fraction` is removed, and it uses a seeded
  0.9 split instead (#114).
- The `shift:` block of `plan.yaml` is removed, and shifts are now env settings
  or the `corruption:` key.
- The `mpc_gd`, `mpc_cem`, `adajepa_gd` and `adajepa_cem` planner configs are
  removed in favour of the `agent` group.
- `planner.eval_every` and per-replan comparison videos are removed.
- The `final_eval/mean_visual_dist`, `mean_proprio_dist`, `mean_div_visual_emb`
  and `mean_div_proprio_emb` metrics are removed.
- The `model/conditioning`, `model/target`, `model/regularizer`, `model/decoder`
  and `model/predictor=none` config groups and the `dummy` encoders are removed.

### Fixed

- The dataset task sources (`task_source=dset`, `random_action`,
  `random_state`) read only each task's segment from datasets that support
  windowed reads. They used to decode the whole trajectory for every task, so
  memory grew with `n_evals` times the trajectory length (two 25k-frame
  episodes and 50 tasks exceeded 160 GB).

- `PointMazeAgentEnv` random start and goal states are now uniform over the
  maze's free space, 0.1 maze units from every wall, on every maze; the Medium
  draws were offset by 0.2 cells toward +x/+y, so every start and goal sat in
  one quarter of its cell, and the U-maze draws covered only the middle of
  each corridor. A goal is redrawn until it is at least the success radius
  from the start. `task_velocity: zero` gives tasks at rest.
#### Data and environments

- Two-room planning with `task_source=dset` no longer crashes at reset on the
  released `wall_single` data.
- A failed Cube conversion now reports its real error instead of
  `Directory not empty`.
- Restoring a stored DM Control state now reproduces the original trajectory
  exactly.
- ManiSkill PushCube now uses the 7-dim controller its data was collected with,
  so you must reconvert push-cube collections and retrain push-cube models.
- The ManiSkill environments now reproduce the mmbench2 frames and timing
  exactly.
- PushT's orientation check no longer always passes for random goals, while
  evaluations with dataset goals were never affected.
- Point-maze renders now match the dataset frames, which had cost point-maze
  evals about 40 or more success points.
- Validation no longer reads training episodes under a random split, so val
  losses on point_maze and tworoom may rise.
- Episodes too short for one training window are now skipped with a warning.
- `jepa-agent[envs-maze]` installs can now build `point_maze` without `cv2`.
- Dataloader workers no longer grow without bound when a dataset reads more
  video files than the decoder cache holds: freed decoder memory is now
  returned to the OS on Linux.
- Loading a dataset in the older DINO-WM layout now says so and names
  `ja data fetch` and `ja data convert`, and the cluster guide, the `env.sh`
  template and the README say what `DATASET_DIR` must hold (#147).

#### Models and training

- A fresh `dino_global` model no longer lets the predictor see future frames.
- `model/encoder=resnet_spatial` now matches the temporal-straightening paper's
  "ResNet (scratch) 14×14×8" runs.
- `dino_channel` models now train on more than one GPU.
- A resumed run now treats `training.epochs` as the total, instead of training
  that many more epochs after each requeue.
- A frozen decoder now keeps its loss terms.
- Open-loop evaluation during training no longer loops forever when every
  trajectory is too short.

#### Planning

- Planning a model without a proprio encoder no longer raises
  `KeyError: 'proprio'` (#116).
- `dset` and `random_action` tasks are now distinct segments, drawn without
  replacement (#128). An `n_evals` above the usable segments raises, and seeded
  draws differ from earlier runs.
- `plan_mpc planner=cem` no longer fails with `TypeError` or silently uses GD's
  100 optimization steps.
- The temporal-straightening MPC protocol now optimizes `objective=all`, as
  upstream does.
- Planning a TD-MPC2 checkpoint no longer crashes.
- Batched AdaJEPA runs no longer fail when episodes succeed at different times.
- Oversized warm starts no longer stretch the GD plan or crash CEM.
- Short episodes in per-sample planning are now padded with the no-op action
  instead of the mean action.

### Security

- A fork PR is no longer reviewed automatically, and a maintainer adds the review
  label to run the review (#66).

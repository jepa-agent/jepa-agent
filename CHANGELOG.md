# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

No version has been released yet. If you work from an earlier checkout, the
Changed and Removed groups list what breaks your configs, data, checkpoints or
results.
### Changed

- **One dataset format: LeRobot v3.0** (#114). Every loader reads a collection
  root of per-split LeRobot v3.0 datasets and nothing else; the legacy
  per-episode `.pth`/mp4 readers, their tests and the options only they had
  (`split_ratio`, `split_mode`, `use_preprocessed`, `use_frame_files`) are
  removed. Convert old data with `python -m jepa_agent.data.lerobot convert`.
  The frames kind keeps a float64 replay master (DMC) float64, carries a
  collector's `manifest.json` into the sidecar, reads `proprio`/`reward` files
  and writes named splits. DMC reads v3 (`scripts/collect_dmc.py` collects,
  converts and removes its staging folder; data paths are now
  `$DATASET_DIR/dmc_<task>`). The ManiSkill, OGBench and Meta-World loaders
  share the collection loader, whose `train_splits`/`val_splits` name split
  datasets (concatenated); `CollectionWriter` (mmbench2 converters) and the
  Meta-World collector convert their staging folders the same way, and the
  Meta-World collector's `--val_fraction` is gone (a seeded 0.9 split). The
  Cube config reads `$DATASET_DIR/cube_single_expert`; the legacy
  `ogbench_cube_convert` CLI is gone (the `ogbench-cube` kind converts).
  PushObj pools move to `<split>/meta/jepa_agent/plan_targets.pkl`.
  `scripts/pusht_segment_stats.py` and `scripts/openloop_decode_metrics.py`
  read v3. The v0.1 suites pin the converted Hub datasets, which also points
  the U-maze suites at DINO-WM's point maze.

- The v0.1 suites load their checkpoints from the Hub (`hf://` model repos pinned
  to a commit, sha256 of `model.safetensors`) instead of a cluster path.

- Pack Cube LeRobot episodes into bounded shared video and data files, preserving
  episode keyframes and verifying every frame after stream-copy joining. Packing
  targets `--chunk-cap-mb` (195 MiB default, shared with the mp4 kind) below the
  200 MiB check on joined videos, and 95 MiB below the 100 MiB check on data
  files — a joined mp4 is slightly larger than the sum of its segments (container
  overhead), which pushed a sum-at-the-cap file past the check. A failed Cube
  conversion now cancels queued work and waits for running workers before the
  temporary directory is removed, so the original error surfaces instead of a
  `Directory not empty` cleanup error.

- LeRobot mp4 conversion copies only `plan_targets.pkl` as an extra by default,
  overridable with `--extra-files` / `extra_files`; unused source files such as
  derived token caches are neither copied nor hashed in the manifest.

- **Two-room planning from the dataset**: the released `wall_single` data stores
  wall and door locations as `(N, T, 1)`, so each task's layout reached the env
  as a one-element list and every two-room planning run with `task_source=dset`
  crashed at reset. The loader now returns them as scalars.

### Added

#### Environments

- PushT and PushObj (`env=pusht`, `env=pushobj`) are available with shape and
  visual shifts in the `envs-pusht` extra, also as the gymnasium ids
  `jepa_agent/PushT-v0` and `jepa_agent/PushObj-v0`.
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
- A Franka arm pushing a deformable rope in Newton (`env=newton_rope`) is
  available in the `envs-rope` extra, with three rope models and batched worlds,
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
- `envs-metaworld` and `envs-rope` can't be installed together, so
  `uv sync --all-extras` must leave one out, and `all` includes neither.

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

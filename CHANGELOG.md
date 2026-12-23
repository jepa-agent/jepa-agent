# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

- Rope observations now use the locally validated close scene view, with a finite
  tabletop, table-derived spawn/action bounds, native robot shadows, and batched
  collection that preserves episode seeds and transition alignment.

No version has been released yet. If you work from an earlier checkout, the
Changed and Removed groups list what breaks your configs, data, checkpoints or
results.

### Fixed

- DMC and Meta-World collectors lock their output through staging and conversion to protect running collections and restore old copies left by interrupted replacements (#185).
- The Cube paper loader accepts frame and frozen-feature cache options, window stride and views for training and cache builds (#186).

- TD-MPC2 resumes within its epoch budget, restores Q scaling, and supports configured, picklable rewards (#182).
- Trainer checkpoints use atomic replacement so interrupted saves preserve the previous checkpoint (#183).
- ResNet18 restores frames to [0, 1] before applying ImageNet normalization; ResNet18 checkpoints trained before this need retraining (#187).
- Cube recorded goals restore raw proprio units before planner preprocessing (#187).
- `InverseDynamicsHead` accepts `trainable` for inference-only heads, and removing the ID loss from its recipe no longer breaks optimizer setup (#187).
- World-model checkpoint saves synchronize recalibrated BatchNorm buffers across DDP ranks (#187).
- Top-down PointMaze planning accepts packed-action checkpoint statistics when every stored move uses the same normalization.
- Egocentric PointMaze validates wrapped simulators, samples unsolved random goals, reports final strict success, and preserves datasets during failed packing.

### Added

- A dataset `data_path` can name a folder inside a Hub repo,
  `hf://<org>/<repo>[@<revision>]/<folder>`: only that folder is downloaded, and run
  records and model cards name it.
- Benchmark v0.5: `projects/ja-benchmark-v0.5/suites` pins 250 planning suites that
- The landing page and docs pages carry link-preview tags, so Slack and social
  sites show the jepa agent logo card.
- Benchmark v0.5: `projects/ja-benchmark-v0.5/suites` pins 250 planning suites that
  compare five training objectives (stop-grad, stop-grad + straightening, SIGReg, SVReg,
  Slow SVReg) on PointMaze, PushT, OGBench Cube, DM Control Reacher and the
  first-person mazes, with the models and task files on the Hub
  (`projects/ja-benchmark-v0.5`).
- `python -m jepa_agent.envs.dmc.reacher_tasks` samples random Reacher tasks, and
  `python -m jepa_agent.envs.pointmaze.ego_tasks` converts top-down maze task
  files into first-person ones.
- The PushT, PointMaze, first-person PointMaze, OGBench and DM Control
  environment pages open with a clip of four training episodes.
- `ja bench expand <matrix>` writes one suite spec per environment, task set,
  model and planner of a matrix file.
- A suite matrix may be a folder: `common.yaml` holds what the suites share and
  each other file its environments.
- A suite's `tasks.file` may be a file in a Hub dataset
  (`hf://<org>/<name>@<commit>/<path>`), and may name `{seed}` with one sha256
  per evaluation seed.
- `ja model push --repo <org>/<name>` publishes to a repo outside the default
  org.
- An `hf://` model path may name a folder after the revision
  (`hf://<org>/<name>@<commit>/<folder>`), for a repo that holds several
  models; only that folder is downloaded.
- DM Control Reacher takes `floor_texture_anchor=center`, which keeps the floor
  pattern centred at any render size.
- First-person PointMaze loaders support `dataset.normalize_action=true`.
- The landing page shows the v0.5 results as charts and has clips for the
  first-person mazes, ManiSkill, Meta-World and the rope task.

- `training.lr_schedule.final_fraction` (default `0`, in `[0, 1]`) sets the
  cosine floor of `warmup_cosine` schedules. JEPA checkpoints record the active
  schedule (`type`, `warmup_steps`, `total_optimizer_steps`, `final_fraction`,
  or `None` without one) and refuse to resume with a changed schedule or
  horizon; older checkpoints without the key resume unchanged.
- `projects/svreg/configs/cosine/ego_{umaze,medium}/slow_svreg_hard.yaml`:
  opt-in warmup-cosine (`warmup_fraction: 0.05`, `final_fraction: 0.1`) variants
  of the first-person maze Slow SVReg configs for hard goals, at the paper's step
  budget.
- `training.bn_recalibrate_batches` (default `0`, off) re-estimates the running
  statistics of trainable BatchNorm layers in the encoder and predictor by cumulative
  averaging over up to `N` no-grad training batches before each world-model checkpoint
  save, leaving weights, frozen modules, RNG state, and training data order unchanged.
- `projects/svreg`: the top-down maze paper settings train on the paper's own
  collections, now public as `jepa-agent/point_maze_umaze_paper5k` and
  `jepa-agent/point_maze_medium_paper20k` (one uniform-random trajectory each,
  packed losslessly), at model frameskip 1 through
  `configs/paper/{umaze,medium}/paper_data.yaml`. Easy-goal settings
  (`svreg_easy`, Medium `slow_svreg_easy`) and planning configs
  (`plan_{umaze,medium}_easy.yaml`) cover the paper's easy maze goals. The maze
  plan configs load the paper's own planning tasks from the same collections
  (`task_source: file`, task seeds 100-102). The shared recipe still reads
  `main`'s collections.
- **Planning runs keep what they executed**: every run writes `episodes.npz`
  with each episode's executed actions (model units and raw env units), its
  success verdict and first-reach step, one row per task in `task_spec.npz`
  (`save_episodes: true` by default), so a run can be replayed in the simulator
  without planning again. Runs also report
  `final_eval/success_rate_any_env_step`, success at any executed env step:
  under `success_check: block_end` it is the `every_env_step` verdict of the
  trajectories the run executed. `final_eval/success_rate` is unchanged.
- `convert_ogbench_cube` takes named splits of given source episodes (`--split NAME=LO:HI`), which may overlap.
- `save_task_success=true` writes each planning task's verdict to `logs.json` as `final_eval/task_success`.
- `projects/svreg` reproduces the paper's Cube cells from the public `jepa-agent/cube_paper80k` collection.
- Reacher paper parity: `dataset.window_stride` keeps every k-th window start
  in the trajectory slicer, the DM Control loader and the shared collection loader
  (`+dataset.window_stride=k` there; checkpoints record it, and
  a resume with another stride is refused); `SmallResNet(pool="avg")` for
  inputs other than 224 pixels; the Reacher env option
  `floor_texture_anchor: corner` draws MuJoCo 3.12's corner-anchored floor on
  older versions; and `projects/svreg/configs/paper/reacher/` with
  `plan_reacher.yaml` reproduce the paper's Reacher result from the public
  `jepa-agent/dmc_reacher_hard_paper5k` collection.
- `+dataset.frame_cache=true` reads each split's frames from a raw uint8 cache instead of decoding its video.
- `+dataset.frozen_features=<name>` serves a frozen DINOv2 backbone's cached output, skipping video and backbone.
- `python -m jepa_agent.data.build_cache` builds frame caches and sharded float16 feature caches beside a dataset's splits.
- **Egocentric PointMaze**: a first-person camera on the point maze with
  reversible unicycle controls (radius 0.25, camera setback 0.10, maze scale 2,
  gear 200, damping 20, a pi/10 turn limit per raw step, speed cap 10, success
  radius 1), deterministic wall styles (`unique` per-face decals by default),
  and heading and pose metrics; top-down defaults are unchanged.
  `python -m jepa_agent.data.envs.point_maze_ego.collect` collects one driving trajectory with a
  manifest and raw-step diagnostics (`drive`, `reflex_drive` or `mixture`
  exploration, optional escape); `python -m jepa_agent.data.envs.point_maze_ego
  pack` turns a train/val pair into a LeRobot v3.0 root, and
  `projects/svreg/collect_pointmaze_ego.sh` collects and packs the U-maze (5k frames)
  and Medium (20k frames) collections. Shared `env`/`dataset` groups,
  train/plan examples, the `pointmaze_recorded` task source (recorded start and
  goal poses with a minimum Euclidean distance), manifest-range planner bounds,
  a scale-aware geometry probe and a rollout video tool.
- Isaac Lab rope training collection through the registered FR3 planar-chain env,
  with LeRobot v3 train/val splits, standard checksums and a training loader
  (`python -m jepa_agent.data.envs.isaaclab_rope.collect`, `dataset=isaaclab_rope`). Collection and
  planning share one fixed camera framing the rope workspace and robot arm.

- SVReg, Slow SVReg and mean-convention VICReg presets provide squared variance
  floors, optional slow channels and a gated identity-residual ViT predictor.
  `projects/svreg` holds the configs and results of the SVReg comparison on PushT,
  U-maze and Medium.
- Inverse dynamics predicts actions from consecutive online latents, with an
  optional loss recipe that adds its head and optimizer group.
- `training.reshuffle_each_epoch` draws a fresh window order every epoch, seeded
  by `training.seed + training.reshuffle_seed_offset`, and drops the incomplete
  last batch when enabled (off by default).
- `training.drop_last` drops the incomplete last train batch in the JEPA, decoder-probe and
  TD-MPC2 trainers (off by default). A JEPA checkpoint records it and resumes only with the
  same setting, and all three refuse it with fewer windows than one batch.
  `training.reshuffle_each_epoch=true` now requires `training.drop_last=true`.
- `training.validate_every_x_epoch` runs the epoch-end validation (open-loop rollouts and the full val pass) every n epochs; 0 skips it (default 1).
- `training.max_steps` caps JEPA optimizer steps, shortens the LR horizon, and resumes partial epochs.
- JEPA checkpoints record completed optimizer steps, and a mid-epoch checkpoint resumes at its next batch. `save_every_x_iterations` and `log_every_x_iterations` count completed steps across epochs, so intervals longer than an epoch fire, with their mid-epoch validation probe; logged `global_step` is the number of completed steps, one more than older runs logged for the same step. A resume skips the done batches without loading them.

- PointMaze leveled evaluation tasks: fixed start/goal sets for U-maze (easy,
  hard) and Medium (easy, hard, long) by geodesic distance band, on the Hub as
  `agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval`, with the
  generator `python -m jepa_agent.envs.pointmaze.leveled_tasks` (#113).
- `task_source=file` reads a task file from a dataset repo with
  `task_spec_path=hf://<org>/<name>[@<revision>]/<file>` (`resolve_hub_file`).
- `projects/temporal-straightening/convert_upstream_checkpoint.py` turns a run of the upstream
  temporal-straightening code into a jepa-agent checkpoint, for the four
  encoders of its Table 1.

#### Environments

- `env=maniskill_pickcube_pose` is PickCube under the 7-D controller of push,
  pull and poke, so one action space covers the four cube tasks (#142).
- The ManiSkill env takes `views`, which stacks the side camera and a wrist
  camera on the channel axis, and `hide_goal`, which stops rendering the goal
  marker (#142).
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
  `python -m jepa_agent.data.envs.dmc.collect` to collect data.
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
- `scripts/diagnostics/render_rope_rollout.py` renders a random-push rope rollout to mp4.
- Environments can now report a distance to the goal, and the `dset` and
  `random_action` task sources can use it to skip tasks that start too close to
  their goal (`min_start_measures`, `min_mean_measures`).

#### Data

- `jepa_agent.data.envs.maniskill.collect.collect` collects ManiSkill episodes
  from ManiSkill3's PPO baseline (`PPOPolicy.official`, pinned on the Hub), with
  or without per-episode action noise and per-step action transforms, and records
  its settings in each split (#142).
- `python -m jepa_agent.data.envs.maniskill.render` renders another camera view
  of a ManiSkill collection by replaying its recorded states, into a new sibling
  collection, taking the task, image size and goal-marker setting from the
  recording and checking the recorded view's pixels first (#142).
- Collection writers (ManiSkill collect and render, the mmbench2 converter)
  refuse an output that already holds a collection unless overwriting, and one
  that overlaps their inputs; they lock the output while writing, swap the new
  collection in only when complete, and list their reports in its manifest
  (#142).
- Fetching a collection from the Hub keeps what was added to the old copy
  locally (rendered views, caches) when it replaces the copy; an old copy with
  no checksum list to tell them by is kept aside whole in `.<name>.local-*`. A
  second fetch of the same collection waits for the first, and a destination
  that is a symbolic link is refused (#142).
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
- `scripts/diagnostics/pusht_segment_stats.py` reports how often the agent touches the block
  and how far the block moves in PushT dataset segments, summarized in
  `docs/envs/pusht.md` (#19).
- Collection loaders take `views`, which stacks camera views on the channel axis
  in the named order: the view a collection records (its manifest's `view`,
  `side` for collections written before it was recorded) from its own video,
  every other from the sibling collection `<collection>-<view>`, which must record
  that view and hold the loaded episodes (lengths and states) (#142).

#### Models and training

- `ConcatEncoder` encodes the named parts of an input, the keys of a dict or the
  channel slices of one tensor, and concatenates their tokens per `fusion`.
- `GridPool` average-pools the square token grid of any encoder.
- `model=jepa_wm_2view` is the default model on side and wrist camera views
  through one pooled DINOv2 (`model/encoder=dino_2view_pool2`), without the pixel
  decoder or proprio.
- A pixel decoder on several camera views decodes each view and stacks the frames
  on the channel axis (`ViewsDecoder`), and the training and planning plots show
  the views side by side.
- `model/encoder=dino_2view` encodes side and wrist views through one DINOv2, and
  `model/encoder=dino_2view_pool2` pools each view's patch grid 2x2.
- The model factory refuses a single-token decoder on a token grid, and a pixel
  decoder on views that are not RGB, not square grids of one size or fused by
  broadcast.
- The model factory refuses a visual `ConcatEncoder` whose parts are dict keys
  instead of `channels`.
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

- Hub ids use the `jepa-agent` org with bare names: collection or model `<name>` is
  `jepa-agent/<name>`, not `agentic-learning-ai-lab/jepa-agent-<name>`; pass `--repo` for a
  lab repo. The umaze and medmaze suites read `hf://jepa-agent/ja-benchmark/umaze` and
  `/medmaze` (the same files as the lab copies the models trained on), the pusht suite reads
  `jepa-agent/pusht_dinowm_noise`, and the docs point at public repos.
- Benchmark v0.5 is renamed v0 (preliminary; v0.1, v0.2 and so on follow until v1, numbered
  apart from the package): `projects/ja-benchmark-v0` and suite names `v0-<env>-...`. Specs
  expanded before the rename name the old entry point: expand them again.
- The benchmark models moved to the model zoo `jepa-agent/model-zoo`, laid out
  `<env>/<method>/<variant>`: `umaze/svreg/ja-v0`, and `egoumaze/svreg/ja-v0-1traj` for the
  first-person mazes. The suites pin its commit; the weights are unchanged.
- `pointmaze_cost_geometry.py` also reads a LeRobot v3.0 collection's `val/` split, such as
  `hf://jepa-agent/ja-benchmark/medmaze`, and samples the same held-out frames as from the
  legacy `.pth` layout.
- An `hf://` data path with a slash in its revision (`@refs/pr/1`) is refused; name the
  commit instead.
- The landing page's benchmark section shows bar charts only, with the plots
  aligned and a shorter caption. The first-person mazes have a bar chart each,
  with a layer per goal level, in place of the line charts.
- Benchmark v0.5 also evaluates first-person UMaze on its `easy` goals, with the
  models selected on `hard`: 250 suites, up from 210.
- README, CONTRIBUTING.md and SECURITY.md are written for outside contributors and no longer describe the repository as confidential.
- The docs site, README, write-ups and newly written Hub model and dataset
  cards link to the public repository, `github.com/jepa-agent/jepa-agent`.
- Benchmark v0.5 moved from `benchmarks/v0.5.yaml` and `projects/benchmark/` to
  `projects/ja-benchmark-v0.5/`. Suite specs expanded before the move name the
  old entry point: expand them again.
- The SVReg paper's Hub collections carry the method name: `cube_paper80k` is now
  `jepa-agent/svreg_cube_80k`, `dmc_reacher_hard_paper5k` is `svreg_dmc_reacher_hard_5k`,
  `point_maze_umaze_paper5k` is `svreg_point_maze_umaze_5k` and `point_maze_medium_paper20k`
  is `svreg_point_maze_medium_20k`. The `projects/svreg` paper configs read the new names at
  the same revisions. The Hub redirects the old names, so older configs still load.
- Collectors, converters and task generators moved from `scripts/` into the
  package, each run with `python -m` (#165). The old paths are gone, with no
  aliases: `scripts/collect_dmc.py` is now `jepa_agent.data.envs.dmc.collect`,
  `data.envs.metaworld_collect` is `data.envs.metaworld.collect`,
  `data.envs.ogbench_convert` and `ogbench_cube_convert` are
  `data.envs.ogbench.convert` and `.cube_convert`,
  `data.envs.isaaclab_rope_collect` (and `scripts/collect_isaaclab_rope.py`) is
  `data.envs.isaaclab_rope.collect`, `scripts/collect_pointmaze.py` is
  `data.envs.point_maze_ego.collect`, and `scripts/pointmaze_leveled_tasks.py`
  is `jepa_agent.envs.pointmaze.leveled_tasks`. The DMC, Meta-World, OGBench,
  Isaac Lab rope and egocentric PointMaze loaders are now `<suite>/loader.py`
  inside those packages, which re-export them, so dataset `_target_`s and
  imports of the `load_*` functions are unchanged.
  `scripts/build_cache.py` is now `python -m jepa_agent.data.build_cache`.
  `scripts/convert_upstream_checkpoint.py` moved to
  `projects/temporal-straightening/`, `scripts/collect_pointmaze_ego.sh` to
  `projects/svreg/`, and `pusht_segment_stats.py`, `render_pointmaze_rollout.py`
  and `render_rope_rollout.py` to `scripts/diagnostics/`.

- PointMaze Medium leveled tasks: the two upper levels are named `medium` (3.5 to 5 cells) and
  `hard` (5 cells and up); they were `hard` and `long`. The task dataset's folders are renamed from
  revision `1d975e7febd96e15aaf46beb71f331c1688d4f05` on, and `point_maze_medium/hard` there now
  holds the 5-cells-and-up tasks. A path pinned to `7ec6f3f763df76538455d138a2572e06c6874870` or
  earlier still loads the old folder names; the task files are the same. The U-maze levels are
  unchanged.
- `seed=N` now trains with seed N instead of seed 0, unless `training.seed` is explicitly overridden (#184).
- JEPA trainer: each `training.save_every_x_iterations` save now gets its own file, `checkpoints/model_step<step>.pt`. It used to overwrite `model_<epoch>.pt`, so only the last step save of each epoch was kept. Epoch-end saves and `model_latest.pt` are unchanged.
- Normalization statistics come from the training split only, and checkpoints
  carry them. Every loader factory computes action, state and proprio mean/std
  over its train split and normalizes val with the same numbers (before: both
  splits together; PushT: fixed DINO-WM constants). The trainers save the six
  statistics as `norm_stats` in every checkpoint and export; planning, resume
  and the decoder probe pass them to the loader, which adopts them and warns
  when the data's own differ. Checkpoints from before this carry none, so
  planning, resuming or probing one on a normalized dataset now requires
  `+dataset.stats_from=train_val` (PushT: `constants`) to reproduce what they
  trained under, or `train` to accept the new rule; the `benchmarks/v0.1` specs
  name the rule their pinned exports trained under. A DM Control column that is
  constant within `train/` alone now refuses to normalize where train+val did not.

- The `ogbench-cube` converter and the collection loader keep float64 states as float64 (LeWM's qpos and qvel).
- Change the Isaac Lab rope observation camera for collection, planning and
  evaluation: eye `(1.35, -0.75, 1.0)` → `(1.15, -0.85, 0.9)`, target
  `(0.5, 0, 0.02)` → `(0.42, 0, 0.18)`, vertical FOV 26° → 45°.
  Old-camera data and checkpoints require compatible camera overrides or
  regeneration/retraining; the new view frames the rope workspace and robot arm.

- Inverse dynamics declares its head under `model.heads`, which now owns
  `hidden_dim`. The loss no longer takes `hidden_dim`, so a command-line
  override of `model.objective.losses.inverse_dynamics.hidden_dim` now fails;
  older checkpoints still load.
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
- The ManiSkill mmbench2 converter now runs as
  `python -m jepa_agent.data.envs.maniskill.convert`, in the new
  `jepa_agent.data.envs.maniskill` package (#142).
- OGBench cube models now train on the arm's proprioception.
- The JEPA trainer's loader workers now serve frames as uint8, and the trainer
  scales and transforms each batch on the GPU, so a batch crosses processes at a
  quarter of the bytes. Datasets built on `jepa_agent.data.visual_obs.VisualObs`
  (every shipped loader) do this; others keep serving finished frames.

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
- Predictor attention uses a fused kernel in evaluation and planning, which is
  faster and uses less memory; plans and checkpoints are unchanged.
- Hydra run directories now include the Slurm job id.
- Model cards name the encoders nested under a `ConcatEncoder` or `GridPool`
  and keep the DINOv2 attribution for a DINOv2 among them.
- An export's `config.json` keeps the model config's key order instead of
  sorting it, so a `ConcatEncoder` reloads with its parts in their order.
- A `Decoder` subclass implements `check_tokens`, which the model factory calls
  to refuse a visual latent the decoder cannot read.
- `DinoV2Encoder.features()` is gone. `frozen_features(x)` maps frames
  `(b, t, 3, H, W)` to the backbone's tokens, `encode_frozen(z)` runs the
  trainable part on them, and a subclass overrides `project(emb)` (as
  `ProjectedDinoV2Encoder` does) instead of `features`.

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

- The v0.1 benchmark suites (`benchmarks/v0.1/`) are removed; benchmark v0.5
  replaces them. Commit `d1d62364` is the last one that holds them.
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
- `VisualProprioEncoder` is removed, and the model's observation encoder is a
  `ConcatEncoder` with the parts `visual` and `proprio`, whose checkpoints load
  unchanged.
- `model.num_proprio_repeat` is removed: every config set it to 1, and a config
  or checkpoint with another value is refused when it builds or loads.
- `scripts/fetch_data.py` is removed; `bin/ja data fetch` and
  `python -m jepa_agent.hub` do the same (#165).
- `scripts/openloop_decode_metrics.py`, a ManiSkill-only open-loop decoding
  score that nothing referenced, is removed (#165).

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
  returned to the OS on Linux. The cache also holds 32 decoders instead of 8
  (`JEPA_VIDEO_DECODER_CACHE`), so a run reading up to 32 videos no longer
  reopens them.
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
- Stop-gradient models trained in bf16 no longer collapse to a near-constant
  latent: the predictor trains with explicit attention and uses the fused
  kernel only in evaluation and planning. Check bf16 models trained since
  2026-10-02 (#135).

#### Planning

- `planner.compile: true` works with compiled predictors again.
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

# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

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

- `ja model push --training-data hf://<org>/<name>@<commit>` names the Hub
  dataset a model trained on in its card, for a run trained on a local copy;
  that dataset's card carries the data's license and credit.
- **LeWM support** (Maes et al., arXiv:2603.19312, #116): `model=lewm` is a
  from-scratch ViT encoder (`ViTEncoder`), `ActionEmbedder` and
  `AdaLNPredictor`, trained by online `pred_mse` plus per-frame `sigreg`;
  `training=lewm` is its recipe (AdamW with weight decay, grad clipping,
  warmup-cosine LR). The trainer gains optional per-group `weight_decay`,
  `training.grad_clip` and `training.lr_schedule`. `projects/lewm` trains and
  plans it, and `benchmarks/v0.1/*-mpc-lewm.yaml` are the v0.1 MPC suites with
  the LeWM checkpoint.
- **Explicit planner action bounds**: plan-level `raw_action_low` /
  `raw_action_high` constrain GD, CEM, and MPPI in raw env-action units,
  normalized with dataset statistics and tiled across frameskip. Both default
  to null to preserve reference behavior.

- Convert LeWM OGBench Cube directly to split LeRobot v3 datasets with parallel,
  verified lossless video encoding; train through the collection loader and
  evaluate with the packaged `plan_ogbench_cube_lewm` preset.

- **LeRobot dataset format v3.0** (issue #114): datasets move to many episodes
  per mp4/parquet file, one complete dataset per split — adopters must not mix
  train and val, so the converter writes `<out>/train/` and `<out>/val/` (and
  any other source subset, e.g. pushobj's `val_T_blur`, each as its own
  dataset) with only a `manifest.json` and a `README.md` beside them.
  `jepa_agent.data.lerobot` adds `LeRobotV3Reader` (a local v3.0 reader: padded
  per-episode tensors, lengths, sidecar fields, frame decode by position with
  one cached decoder per video file) and a converter CLI,
  `python -m jepa_agent.data.lerobot convert mp4 --src <src> --out <out>`
  (PushT-family per-episode mp4s, stream-copied with snapped timestamps and
  every decoded frame verified) and `convert frames --src <src> --out <out>` (raw `.pth`
  point-maze/two-room layouts, re-encoded losslessly with `libx264rgb -qp 0`;
  frames beyond the states or `seq_lengths` keep their row with `valid=False`
  and zeroed low-dim). The mp4 kind writes one dataset per source subset
  folder; the frames kind has no source split, so membership is computed
  exactly as `split_traj_datasets` on the full dataset
  (`--split-ratio`/`--split-seed`, defaults 0.9/42), written as `train/` and
  `val/` in the order the legacy split's subsets list them. Each split's
  sidecar records its name, the parent dataset and (frames kind) the split
  rule, and `info.json`'s `splits` is `{"<its name>": "0:N"}`. Loaders read
  the split folders and never
  re-split: when `<data_path>/train/meta/info.json` exists, train is
  `<data_path>/train` and valid is `<data_path>/val` (`n_rollout` keeps the
  first n episodes of each split); the legacy seed-42 random re-split applies
  only to a layout without those folders. `PushTDataset`, `PointMazeDataset`
  and `TwoRoomDataset` dispatch on a `meta/info.json` under `data_path` and
  read through the reader with unchanged semantics; with `normalize_action`,
  both splits share one set of statistics, over the valid rows of the two
  folders together — bitwise the legacy loaders' over the whole dataset (a
  dataset constructed directly on one split folder uses that split's own).
  Configs need no changes.
  New deps in the `train` extra: `pyarrow`, `imageio-ffmpeg`.
- **v0.1 benchmark suites** (`benchmarks/v0.1/`): point-maze umaze, point-maze
  medium, two-room and PushT, each under open-loop GD, closed-loop MPC (the paper's every-frame
  objective; PushT: staged) and open-loop CEM. Each environment's suites
  share one pinned temporal-straightening baseline checkpoint and task file. The
  umaze suites read DINO-WM's point_maze release at `${DATASET_DIR}/point_maze`,
  and the medium suites the 4,000-trajectory medium release at
  `${DATASET_DIR}/point_maze_medium`.
- **Release docs**: `RELEASING.md` covers versioning and cutting a release; release
  notes come from the version's CHANGELOG section. The go-public procedure moves to
  the private ops docs, and the repo docs no longer describe the private mirror.

### Fixed

- **`dset` and `random_action` draw trajectories without replacement** (#128):
  each task is a distinct trajectory, where uniform draws could plan the same
  one twice. `n_evals` above the number of usable trajectories now raises
  instead of repeating them; `random_state`, which borrows the sampled
  trajectories' params, needs as many too. Seeded draws differ from earlier
  runs, so `dset`-based results are not reproduced draw for draw.

- **Planning a model without a proprio encoder** (#116): the planning
  objectives raised `KeyError: 'proprio'`, since `encoder.split` omits the key
  when proprio is ablated; they now treat a missing key as no proprio term.

### Security

- **Advisory review workflow**: a fork PR is no longer reviewed automatically
  when it opens; a maintainer adds the review label to run it (issue #66).
  Branches of this repo are reviewed on open as before.

### Added

- **Docs site**: MkDocs Material site (`mkdocs.yml`, `docs/`, `scripts/docs/`)
  plus a placeholder landing page, built for Cloudflare Pages by
  `scripts/docs/build.sh` (staging by default: crawlers blocked).

- **Wheel CI and nightly tier** (issue #66): the `wheel` job builds the wheel,
  installs it into fresh venvs (the core, then the `train` extra on CPU) and runs
  `scripts/ci/wheel_smoke.py`. The smoke imports the package, composes the `train`
  config through `pkg://jepa_agent.configs` and takes one step through a tiny
  world model. A nightly workflow runs the `slow` tier and the wheel smoke on main.
- TD-MPC2 (Hansen et al., ICLR 2024) as a second world-model family, trained
  offline and goal-conditioned on the same trajectory datasets as the JEPA
  world models and evaluated under the same goal protocol
  (`projects/tdmpc2/README.md`). `jepa_agent.models.tdmpc2`: SimNorm latent;
  `TDMPC2Encoder` over a swappable visual trunk (`Conv512Trunk`, the default:
  the original's pixel path at 224 px, SimNorm directly on 512 conv features
  with the always-on shift augmentation; `ConvTrunk` with a two-layer
  projection; or a JEPA recipe such as the split `ProjectedDinoV2Encoder`); goal-conditioned reward / Q-ensemble /
  policy heads with symlog two-hot regression and EMA target Qs; dynamics is
  the shared `MLPPredictor` over one action token (fs actions scaled into the
  model's `[-1, 1]` range by `action_scale`), so the GD/CEM planners can drive
  it through `rollout` too. `training/train_tdmpc2.py` (root config `train_tdmpc2`):
  hindsight-relabeled horizon windows with rewards from `env.evaluate` or a
  shaped state distance, the full TD-MPC2 update, in the original's
  [-1, 1] action range (`action_scale`) with its episode-length discount
  heuristic (`training.discount: auto`). `planner=mppi`
  (`planning/planners/mppi.py`): the TD-MPC2 planning loop behind
  `BasePlanner`, horizon in env steps, discounting with the checkpoint's
  training discount. Config groups `tdmpc2/encoder`
  (`conv512`, `conv`, `dino`) and `tdmpc2/predictor` (`mlp`); `projects/tdmpc2`
  entry points (`train.py`, `plan.py`, `train_decoder.py`). `tests/parity`:
  numerical parity against the reference implementation, opt-in via
  `TDMPC2_REF` under the reference's pinned torch (`projects/tdmpc2/README.md`).
- `WorldModel` (`models/base.py`): the composition every family shares —
  `encoder`, `action_encoder`, `predictor`, `heads` — with `encode`,
  `predict`, `rollout` / `rollout_from_z`, `head` / `decode` implemented once and `trainable:
  false` heads frozen there. `JEPAWorldModel` adds the objective and
  `forward`; `TDMPC2` its value heads and update. `load_model` returns one,
  and the evaluator, planning session and open-loop eval type against it.
- Checkpoint kinds: checkpoints carry a `kind` (absent = `world_model`, so
  existing files load unchanged); `MODEL_KINDS` maps each kind to its builder
  and component list, and `load_model()` rebuilds any kind.
- Decoder probe for any `WorldModel` checkpoint: `jepa_agent.training.train_decoder`
  (root config `train_decoder`, `ckpt_path=<checkpoint>`, head via
  `model/head@decoder=<vqvae|transposed_conv>`) freezes the model, attaches the
  head under `heads.decoder` (stored `trainable: false`), and fits it with the
  objective's `ReconMSE` terms on detached latents (`recon_mse` on the encoder
  latents; `pred_recon_mse` on the model's own `rollout`, weight 0 by default:
  monitored, since a decoder trained on predictions hides prediction error).
  Replaces the copy-the-checkpoint-and-resume-frozen decoder stage;
  `projects/temporal-straightening/train_decoder.py` is the JEPA-arm entry
  point and `projects/tdmpc2/train_decoder.py` the TD-MPC2 one (`plan.py ...
  decode_for_viz=true` then renders imagined rollouts).
- `models/layers.py` (`NormedLinear`, `mlp`, `weight_init`) and
  `models/predictors/mlp.py` (`MLPPredictor`).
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

- **`ja bench`** (issue #76): reproducible planning benchmarks. A suite spec
  (`benchmarks/v0.1/pointmaze-cem.yaml`, now pinned to its artifacts) names
  the entry point and config, dataset (one revision, which
  an `hf://` data path gets appended), task file and checkpoint — both
  sha256-verified before anything is submitted — and the evaluation seeds; its
  `sbatch:` options are resource and scheduling flags only, normalized to one
  `--name=value` token each so a value cannot be read as the launcher's flag.
  The three path fields may name environment variables as `${NAME}` (only
  that form), expanded against the submitting shell so a committed spec names
  no user's directories — `env.sh` gains `JEPA_ARTIFACTS`, the shared
  read-only benchmark artifacts, checked against `$HOME` and bound into the
  container like every storage path, and noted by `ja doctor` when unset,
  since only benchmarks need it — with both the original text and the
  expanded path recorded in the manifest and the spec snapshot, so no job
  depends on its own environment for them.
  `ja bench run <spec>` writes the spec into the run root as a snapshot,
  paths already expanded, whose digest the manifest records, resolves an
  `hf://` dataset revision to its
  immutable commit before anything is submitted — every seed's command line
  pins that commit, so a revision that moves later changes nothing a run runs
  on or names (a local data path is carried unverified) — writes the full
  `manifest.json` before submitting — a task the scheduler starts the moment
  the array exists needs it, and the job ids are filled in once submit answers
  — and submits one array, a task per seed, each in its own run directory under
  `${BENCH_DIR:-$SCRATCH/jepa-bench}`, handing the launcher the resolved root
  as `BENCH_DIR` so the runs are bound into the container wherever they land.
  Each task re-verifies the pinned files where it runs, stamps an execution
  provenance file (verified digests, `uv.lock`, the image the job runs, the
  commit — best-effort — and its start and end times, plus the dataset the
  manifest pinned: its revision and the commit resolved at submit) and then
  writes a versioned `record.json`: its `final_eval/*` metrics, resolved
  config, and that provenance — only what the
  task itself wrote, so re-recording reproduces it; a field that cannot be
  determined is marked unavailable. `ja bench table <manifest>` aggregates the
  records — mean ± sample SD per metric over the seeds that recorded, with
  missing, duplicate and non-finite runs and each metric's gaps (the seeds
  whose record lacks it) listed, never averaged, and records checked against
  the manifest (suite, seed, schema) before they count — and echoes the
  checkpoint identity the records share (refusing records that name more
  than one), so a table published as a model's results is bound to the
  weights it measured; against a baseline JSON it adds per-metric deltas and
  regression flags.

- **`bin/ja`**: one entry point instead of script paths. `ja submit` runs the
  Slurm launcher (and, where there is no Slurm, says to submit from the cluster
  login node); `ja data` runs `jepa_agent.hub` from the checkout's `.venv`
  (and says how to get one); `ja doctor` is a read-only check of `env.sh`,
  `containers/IMAGE`, the SIF for it, the venv and its stamp, `$HOME` paths, the
  login-node tools and `sbatch`, skipping the Slurm-only checks off-cluster —
  on a cluster a missing venv, stamp or SIF is a warn, since the next
  `ja submit` builds it in a prep job. The script finds the checkout from its
  own real path, so calling `bin/ja` and a PATH symlink both work from any
  directory; `scripts/slurm/submit` keeps working directly, and `bench`
  arrives in stage 2 (#76).

- **`scripts/slurm/submit`** runs a job, a `--sweep` or a `--commands` file; when the venv or the image pinned in `containers/IMAGE` is stale, a CPU prep job pulls the image and runs `uv sync` first, so nothing is built by hand or on the login node. The launchers move from `scripts/torch/` to `scripts/slurm/`; the image gains uv 0.12.21.
- **`AgentEnv.measure(state, task)`**: an opt-in dict of named measures of a
  state against a task, in the env's own units, beside `evaluate`; every env
  that opts in reports `goal_distance`, how far the state is from the task's
  goal (a measure, not the success test).
  PointMaze: the geodesic around the walls and the straight line; PushT: the
  agent-plus-block gap, the block's translation and rotation, and agent-block
  contact from the sim's own geometry; OGBench: the cube's block and arm
  distances and the point mazes' scaled straight line. The vector envs fan it
  out per member. The `dset` and `random_action` task sources take
  `min_start_measures` and `min_mean_measures` (`base/plan.yaml`): a segment is
  kept only if each named measure of its start, or its mean over the segment's
  frames, clears the value, and a start already at the goal is rejected; with
  both empty the draws are unchanged.

- `scripts/pusht_segment_stats.py` and a "Dataset segments" section in
  `docs/envs/pusht.md`: per split, the agent-block contact ratio and the
  block's start-to-goal translation and rotation over every `goal_H` segment
  of `pusht_noise`, `pushobj` and `pushtonly`, and over the AdaJEPA task pools
  (`--segments`, the `plan_targets.pkl` files `task_source=segments` reads)
  (issue #19). Train and val agree in every collection; `pusht_noise` has
  11.5% / 5.5% of segments with no contact and a mean block translation of
  40 / 35 px, the AdaJEPA collections at most 3.4% and about 120 px. The
  JSON report records the sha256 of every input file, and the doc lists them.
- **Exported weights**: `export_weights(checkpoint, out_dir)`
  (`jepa_agent/models/export.py`, also
  `python -m jepa_agent.models.export <checkpoint> <out_dir>`) writes a
  finished run's model as `model.safetensors` + `config.json` — the exact
  state dict `load_jepa_wm` rebuilds from the checkpoint, the model config,
  `action_dim`/`proprio_dim`, and provenance (the checkpoint's sha256, its
  epoch, frameskip, and the git commit and dataset it recorded; checkpoints
  now record both, the dataset's resolved Hub commit included). The output is
  deterministic, and `load_jepa_wm` accepts an export directory like a
  checkpoint file, building the same model. `training.export_weights: true`
  makes the trainer write `export/` at the end of a successful run (off by
  default; the final state is checkpointed first when the save cadence did
  not reach it, and training checkpoints stay `torch.save`, so exact resume is
  unchanged). `safetensors` is now an explicit `train` dependency.
  Publishing to the Hub stays a separate, explicit step.
- **Collections from the Hub**: every dataset config's `data_path` also
  accepts `hf://<org>/<name>@<revision>`, resolved through
  `huggingface_hub.snapshot_download` (`jepa_agent/hub.py`); the commit it
  resolved to is logged. `scripts/fetch_data.py fetch <name>` downloads
  `agentic-learning-ai-lab/jepa-agent-<name>` into `$DATASET_DIR/<name>` and
  verifies its `checksums.sha256`; `push` writes the checksums and a dataset
  card and uploads a local collection (also `python -m jepa_agent.hub`;
  the module imports no torch, so it works from a core install). `fetch` stages the download and verifies it before replacing an older copy, and
  refuses a repo without checksums unless told otherwise. `huggingface-hub` is a
  core dependency.
- **PR message format**: CONTRIBUTING.md "The PR message" and the PR template
  fix the sections (Summary, optional Decisions, Results when an experiment,
  a config or a reported number changes, Test plan, Checklist)
  and what goes in each; `scripts/check_pr_message.py` checks a draft's shape.
  `AGENTS.md` points every coding agent at `CLAUDE.md`.
- **Cluster base image** (`containers/Dockerfile`, workflow `build-image.yml`):
  the OS layer for containerized jobs, CUDA/cuDNN plus a minimal FFmpeg 7 built
  from source (no GL or VA-API dependencies, so nothing shadows the driver's
  EGL), OSMesa/EGL and jemalloc, with no Python environment inside. CI builds one OCI image per CUDA
  variant (`cuda13.0`, the default, matching the locked torch build; `cuda12.8`) on every change to the recipe, checks it
  under Docker and, derived into a SIF, under Apptainer, and publishes it as
  `ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>` (plus dated and
  commit tags). Clusters derive the SIF with `apptainer pull docker://...`;
  `docs/cluster.md` and `scripts/slurm/env.example.sh` say how. jemalloc ships in
  the image at `/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`, which `env.sh`
  preloads, so no per-user library is needed. Under Apptainer `--nv` the image's
  own glvnd front ends lead `LD_LIBRARY_PATH` and the bundled NVIDIA EGL vendor
  file lets glvnd reach the driver's `libEGL_nvidia`, so `MUJOCO_GL=egl` renders
  on the GPU inside the image.
- **SIGReg objective term** (`jepa_agent.models.objectives.SigReg`,
  `+model/loss@model.objective.losses.sigreg=sigreg`): LeJEPA's sketched
  isotropic-Gaussian regularizer (Epps--Pulley statistic, arXiv:2511.08544),
  a faithful port of the public reference implementation with values pinned
  in tests. A loss term may declare hyperparameters of its own (`Loss.params`,
  beyond the shared fields and `weight`); SIGReg's — slice count, integration
  grid, `width_scaled` — are plain keyword arguments with the reference
  defaults, and `slice_seed` (a port addition; the reference draws its
  directions from the global RNG) seeds the per-step direction draw. Slices
  redraw on every training forward through a checkpointed step counter, and
  `width_scaled` optionally divides the value by the representation width.
  Under a process group the characteristic-function means are reduced across
  ranks before squaring and the sample count is the global one, as in the
  reference, so distributed runs score the concatenated batch.

- **Newton environment package** (`jepa_agent.envs.newton`, extra `envs-rope`):
  a Franka FR3 on a table in [Newton](https://github.com/newton-physics/newton),
  with the engine plumbing separate from the task. `NewtonScene` owns the model,
  the worlds, the solvers, the GPU IK that drives the arm, the headless cameras
  and the push primitive; `franka.py` owns the FR3, its gains and the welded
  stick tool. A task adds only the object it manipulates, through four hooks
  (`_emit_object`, `_object_solver`, `_register_object_attributes`,
  `_mujoco_budget_per_world`). Observations and videos are raytraced by Warp
  (`SensorTiledCamera`), so no GL context is needed — they work over SSH and on
  cluster nodes.

- **Rope manipulation env** (`jepa_agent.envs.newton.rope`, registry name
  `newton_rope`, config group `env=newton_rope`, docs: `docs/envs/rope.md`): the
  Franka pushing a deformable rope. A 4-D planar push primitive — one action is a
  whole approach/sweep/retract/return, not a joint command — one frame per
  primitive, dummy proprio, rigid-transform goals and a symmetric Chamfer metric,
  in SI metres over the Franka's measured workspace. `evaluate` is pure numpy, so
  it scores stored states in a dataloader worker without Newton or a GPU.

  The rope has **three models behind a `rope_model` knob**. `mujoco_chain`
  (default) is rigid capsule links on hinges off a planar root — **14 rope DOF**
  (3 root + 11 hinges), strictly in-plane — handed to the same MuJoCo solver that
  runs the arm, so there is no second solver and no coupling. `xpbd_chain` is the
  same articulation on `SolverXPBD` coupled to the arm by `SolverCoupledADMM`,
  2.3x slower per frame and a genuinely different trajectory distribution (28 mm
  median divergence after one push against a 0.5 mm nondeterminism floor).
  `vbd_cable` is a Cosserat rod (`newton.Rod`) on `SolverVBD`, fully 3-D at 44
  DOF. All three discretize the rope into `rope_segments` capsule bodies and
  share one state layout, one metric and one action space, and every sim-backed
  test runs against all three — but states are **not** interchangeable across
  them, because the orientation half means different things.
  `chain_bend_stiffness` therefore defaults per model: MuJoCo needs ~3x XPBD's
  hinge spring or the rope folds onto itself in 4 of 5 rollouts.

  **The arm returns home at the end of every push**, before the observation is
  taken, so the rendered frame is a function of the rope state alone: the action
  is a push primitive and the arm is its mechanism, not part of the episode
  state. `settle_frames` is sized by the controller's residual lag (0.3 mm of tip
  error at 60 frames, 6.7 mm at 20 — about one observation pixel, pointing along
  the push that just happened).

  Solver budgets (`substeps=8`, `admm_iterations=2`, `xpbd_iterations=8`) were
  chosen by scoring configs against a 2.4x-more-work reference over 5 seeds x 4
  pushes from identical starts with identical actions: ~1 cm is this simulation's
  own resolution and `SUCCESS_CHAMFER_M` is only twice it (`docs/envs/rope.md`,
  "Cost"). `push` also has a distance gate (`travel_speed`, `contact_gate`) that
  can move the tool faster where it is clear of the rope; it is off by default,
  because the arm's PD tracking cannot follow a faster target and the resulting
  late contact drove the sim non-finite.

- **Batched rope env** (`jepa_agent.envs.newton.rope.vector.RopeVectorAgentEnv`):
  N environments as N worlds inside **one** Newton model, not N processes,
  because the env is kernel-dispatch bound — frame cost is flat from 4 to 96 rope
  bodies. 64 worlds cost 1.46x one world's frame time while doing 64x the work,
  and contact pairs stay linear in the world count, which is what keeps the
  unfiltered `CollisionPipeline` that ADMM coupling needs viable at scale.
  Implements the existing `VectorAgentEnv` contract, except `sub_env`, which
  raises: the members are worlds in one model, not separable envs.

  Worlds are replicated without spatial offset — they share coordinates, Newton
  keeps them in separate collision groups, and the tiled camera renders each
  separately. That independence is asserted directly, since it would otherwise
  fail silently: identical actions give identical worlds, and a world's outcome
  does not shift when its neighbours act differently, both to within 0.7 mm.

- `scripts/render_rope_rollout.py`: renders a rollout of random push actions to
  mp4 (with `--rope-model`) as three labelled panels — a wide scene view, the
  env's own 224² observation, and the goal (the env rendered at `state_g`, the
  same frame `planning.tasks.from_random_state` keeps as the `ObsGoal` an agent
  is shown).
- The `envs-rope` and `envs-metaworld` extras are declared as **conflicting**
  (`[tool.uv] conflicts`): metaworld 3.1.1 hard-pins `mujoco==3.3.0` while
  `newton[sim]` needs `mujoco>=3.12`, and neither pin is ours to loosen. `all`
  now means "everything that can coexist" and holds both out; `uv sync
  --all-extras` must drop one of the two and says so. CI drops a different one
  in each job, and mypy runs once per side, so both stay covered.
- Meta-World MT50 environment (`envs/metaworld/`, `envs-metaworld` extra:
  metaworld/gymnasium/mujoco≥3.2). All 50 v3 tasks are registered as
  `metaworld_<slug>` behind a single `MetaworldAgentEnv` on the `AgentEnv` contract
  (`reset`/`step`/`evaluate`/`sample_random_start_state`/`sample_random_goal_state`),
  composing a lazy `metaworld.MT1` sim (`SyncVectorAgentEnv` only). One uniform
  `MetaworldTask` (obs is task-uniform) carries the state layout
  (`obs‖success‖mocap‖qpos‖qvel‖rand_vec`) and `restore` (reproduces the recorded scene —
  the task variation's `rand_vec` re-runs `reset_model`, plus the mocap target and goal
  site). Success is Meta-World's own native `info["success"]` flag,
  carried in the state and read back by `eval` for all 50 tasks (exact; recomputed via
  `evaluate_state` on restore) — the valid plan-time goal source is `dset_final`. Goals are
  not synthesized: there is no `goal_from_init` and `sample_random_goal_state` is left to the
  base `AgentEnv` default (raises), since a synthetic goal's `qpos` would keep the object's
  start pose and mis-render the goal image; see
  `docs/envs/metaworld.md`. Env configs `configs/env/metaworld_<slug>.yaml`;
  `tests/envs/test_metaworld.py` (pure-numpy `TestSuccessCriterion` + a sim-backed
  `env`-tier smoke).
- Meta-World data pipeline, with collection and loading split (mirrors ManiSkill):
  `data/envs/metaworld_collect.py` drives the sim (scripted `ENV_POLICY_MAP` oracle)
  to write the on-disk layout (`manifest.json` + `states/actions/proprios/seq_lengths.pth`
  + `obses/episode_XXX.pth`, outgoing actions), while `data/envs/metaworld.py`
  (`MetaworldDataset` / `load_metaworld_slice_train_val`) is a sim-free loader
  (random `split_ratio` or named `episode_split`). Dataset configs
  `configs/dataset/metaworld_<slug>.yaml` (×50); `tests/data/test_metaworld_dataset.py`
  is sim-free (synthetic collection).
- **Reduced-precision planner rollouts** (opt-in, `planners/base.py`): `CEMPlanner`
  and `GDPlanner` take `precision`: `fp32` (default), `bf16` (autocast over the
  rollout) or `bf16-full` (plans with a private bf16 copy of the world model,
  refreshed from it at every plan, and casts the planner's inputs; the shared
  model stays fp32 for reporting and adaptation). The objective, the top-k ranking
  and GD's action tensor stay fp32; off CUDA both modes warn and run fp32. Write-ups:
  `projects/planning_optimization/reduced_precision.md`, `full_cast_precision.md`.
- **Compiled planner predictor** (opt-in, `planners/base.py`): `compile: true` on
  `CEMPlanner` or `GDPlanner` runs the world-model predictor through
  `torch.compile`. The compiled wrapper belongs to the planner and is passed to
  `rollout_from_z` per call, so a world model shared with another planner keeps
  its eager predictor. Write-up: `projects/planning_optimization/compiled_predictor.md`.

### Changed

- **Planning progress on disk**: each replan's record goes to `per_iter_logs.json`, and a batched run's `mpc/success_rate` point to `logs.json` and wandb, as soon as that replan finishes instead of after the last one, so a long or interrupted run shows its success over replans. Values and file formats are unchanged; a per-sample run's pooled curve still needs every sample and is written at the end. On wandb, `mpc/success_rate` is plotted against its logged replan `step` (`define_metric`), since its points now land between the planners' own logs.
- **`ja bench run`** checks an `hf://` checkpoint's pin against the sha256 the
  Hub records for `model.safetensors` at the pinned commit, without downloading
  the model on the login node. Each task still hashes the real file where it
  runs. A repo you can't download from (e.g. gated), or whose weights are
  missing or not LFS-tracked, is refused.
- **`ja model push`** stages its copy of the export in the default temp
  directory (`$TMPDIR`), so an export in a read-only folder can be pushed.
- `TrajSubset` no longer forwards per-episode storage (`states`, `actions`,
  `proprios`, `load_visual_frames`, `get_frames`): by attribute a split would
  read the parent's episode numbering. Slicers read episodes through the new
  `read_episode_window`, which maps split indices and picks the dataset's
  fastest path; the TD-MPC2 hindsight slicer shares it (it used to carry its
  own copy of the fast path, without the mapping).
- Training modules named by what they train: `training/train_jepa_wm.py`
  (was `trainer.py`). Shared plumbing has homes by role: `MetricAccumulator`
  in `jepa_agent.logging`, `LATEST_CKPT` in `models/checkpoint.py`,
  `seed_everything` and `move_to_device` in `jepa_agent.helpers`.
- Hydra run directories carry the SLURM job id
  (`${now:...}-${oc.env:SLURM_JOB_ID,local}`), so a run dir names its job.
- **Cluster image pin** (`containers/IMAGE`): bumped to the `cuda13.0` build that ships uv, so the submit prep job's `uv sync` finds it in the image.
- **`scripts/slurm/submit`**: `--sweep` and `--commands` arrays no longer run at most 16 tasks at a time; they run unthrottled unless `--max-parallel N` is given.
- **`ja bench run`**: `--max-parallel N` caps the suite array's concurrency and is recorded in the manifest.
- **Public base image**: `ghcr.io/agentic-learning-ai-lab/jepa-agent-base` pulls
  without a login; `containers/README.md` gives the commands, and the image's
  labels describe it and link its docs. The env template and launchers use
  `APPTAINERENV_*` (Apptainer warns on every `SINGULARITYENV_*` variable).
  `APPTAINER_TMPDIR` is no longer set; remove it from an existing `env.sh`, since
  pulls must unpack on node-local disk (`docs/cluster.md`).

- **Fused attention in the predictor** (`models/predictors/vit.py`): one
  `scaled_dot_product_attention` call replaces matmul -> mask -> softmax ->
  dropout -> matmul, so the fused backends never materialise the full attention
  matrix (the CPU math fallback still does). The
  mask must be bool (True = may attend); `Attention.forward` now raises on any
  other dtype, because a float mask is added to the scores instead of filtering
  them and would attend everywhere while still running. Mathematically
  equivalent but not bit-for-bit: a fused kernel reduces in a different order,
  measured at 1.2e-07 maximum absolute difference in eval mode, with both
  paths in float32 -- this isolates the kernel swap and says nothing about
  reduced precision, where the same comparison is ~3.4e-03. Attention
  dropout now runs inside the kernel and draws from a different random stream
  than the `nn.Dropout` it replaces -- planning is in eval mode so plans are
  unaffected, but training with the shipped dropout of 0.1 follows a different
  trajectory, and whether it trains equally well is untested. Checkpoints are
  unaffected: the removed `Softmax`/`Dropout` modules carry no state and
  `Attention.state_dict()` keys are unchanged.
- **`JEPAWorldModel.rollout_from_z(z, act)`** (`models/jepa_wm.py`, design:
  `docs/design/world-model.md`): rolls out from already-encoded seed latents;
  `rollout(obs_0, act)` is now a wrapper that encodes and calls it. Planners use
  it to encode the starting frames once per plan and repeat the latent, instead
  of repeating the pixels and re-encoding them for every candidate -- removing
  `opt_steps x n_evals` encoder passes per plan. The single-step-prediction
  guard still runs before any encoding.
- **Nothing on `$HOME` on the cluster**: `scripts/slurm/env.example.sh` now points
  each tool the stack uses at scratch by its own variable (uv, Hugging Face,
  torch.hub, triton, inductor, CUDA's JIT cache, the XDG cache home, matplotlib, apptainer's cache
  and config dirs, W&B's run, cache, settings and staging dirs) and sets
  `APPTAINER_HOME`, which the container launchers pass as `--home`, so the home a
  containerized job sees is on scratch too; the launchers call `apptainer` by
  name, require its three variables and create their directories, and refuse a
  job submitted from a checkout under `$HOME`, which `--home` leaves unmounted. The XDG config and data homes are left
  alone on purpose.
  `docs/cluster.md` states the rule ("Nothing on $HOME") and the one-time
  setup sources `env.sh` before the first `uv sync`.
- **Success is judged at the end of each executed block by default** — the
  DINO-WM protocol. The episode used to OR the env's verdict at every env
  step of a block, so a trajectory that crossed the goal region mid-block
  and left it again counted as a success. `BatchEpisode` / `run_episode`
  take `success_check` (`jepa_agent.agents.episode.SuccessCheck`), and the
  plan config has the key next to `max_replans`: `block_end` (default)
  counts only the state the executed actions end in; `every_env_step`
  keeps the old rule. `evaluate` still runs on every state, so the per-step
  metrics and `Feedback.success` are unchanged; only what `done` counts (and
  so `success_rate` and the reach steps) moves. Success rates of runs with
  frameskip > 1 or `n_taken_env_steps` > 1 are not comparable across the
  two settings.
- Adding `envs-metaworld` pins `mujoco` to 3.3.0 (metaworld's cap; still ≥3.2, in-spec
  for `envs-maze`/`envs-maniskill`).
- The cluster launch template (`scripts/slurm/env.example.sh`) and
  `docs/cluster.md` now default MuJoCo rendering to `MUJOCO_GL=egl` on GPU
  nodes, with `osmesa` documented as the CPU-only fallback. osmesa is ~200x
  slower per frame (1183 vs 5.6 ms per step+render on the ogbench maze) and
  turned a 50-episode MPPI eval into a 3h timeout; the same eval takes 7
  minutes under EGL. No MuJoCo env sets a `MUJOCO_GL` default in code; the
  environment configures rendering (docs/design/envs.md).
- One loader and one writer for every converted collection: `data/collection.py`
  (`CollectionDataset`, `CollectionWriter`, the layout's contract) and
  `data/mmbench2.py` (the raw mmbench2 regime format), bound per env by
  `data/envs/maniskill.py` / `ogbench.py` and their converters — the OGBench
  loader was a copy of the ManiSkill one importing its private helpers. The
  layout's `proprio.pth` now carries the task's real proprio width
  (`proprio_dims_real` in the manifest; older manifests load unchanged), sliced
  and normalized on load like the other loaders do, so envs with
  proprioception (OGBench cube) train on it.
- Action conversion arguments and attributes are named `action_spec` throughout
  the episode driver, episode views, planners, and planning session.
- **Env contract** (`jepa_agent.envs`, design: `docs/design/envs.md`): one ABC,
  `AgentEnv`, with three verbs — `reset(seed, state)`, `step(actions) ->
  (frames, states)`, `evaluate(state, task) -> EvalResult` — plus
  the opt-in `sample_random_start_state` / `sample_random_goal_state` and `close`. `VectorAgentEnv`
  (an ABC) mirrors it with a leading env axis; `SyncVectorAgentEnv` stays in
  `envs/vector.py` and the subprocess `AsyncVectorAgentEnv` moves to
  `envs/vector_async.py`, so `envs/vector.py` imports without gymnasium.
  `CorruptionWrapper` implements the same ABC over an inner env.
- **The task is a value.** `evaluate(state, task)` is pure: the env remembers
  nothing about an episode (no bound goal, no stored start or state). `task` is
  what the env judges against — a goal state for the four envs here, `None` for
  an env whose task lives in the world, an instruction or image later; a
  goal-state env raises `TypeError` on `None`. The episode holds one task per
  episode (`BatchEpisode(..., tasks=)`, `run_episode(..., tasks=)`) and is the
  only place a task and a live state meet. The env no longer builds `Feedback`:
  `BatchEpisode.step` calls `env.step`, scores every state of the block with
  `env.evaluate(states, tasks)`, prepends its own acted-on frame, and hands the
  agent `Feedback(obs, success, executed, episode_idx)`, all four fields
  required. Goal-free episodes (all-False verdicts) no longer exist.
- **`PlanTargets` is `TaskSpec`, and a task is data.** `TaskSpec(env_name,
  state_0, params, state_g, goal, goal_H, gt_actions)` holds the B tasks a run
  is scored on: start states and per-episode env knobs, `state_g` as what the
  env judges against (`None` for an env that judges by itself), and `goal` as
  what the agent is shown (an `ObsGoal`; a `TextGoal` saves and loads too; `None`
  for an agent that needs no target — `BaseAgent.reset` takes `Goal | None`,
  and a planner-backed agent raises `TypeError` on it like on any other
  format it does not plan toward); no
  start observation (the episode starts from its own reset's frame). Every
  field is checked against one B at construction, `len(spec)` is B, and
  `prepare_task_spec` checks B against `n_evals`, the seeds, and the vector
  env; a segments file with fewer than `n_evals` segments raises instead of
  shrinking the batch. `TaskContext.dset` is a `TrajDataset` or `None`. It is
  saved as `task_spec.npz` (arrays plus JSON meta, no pickle) and `load(path,
  env_name)` refuses another env's spec. Task sources are `TASK_SOURCES` /
  `prepare_task_spec(task_source, TaskContext)`; the config keys are
  `task_source` (was `goal_source`) and `task_spec_path` (was
  `goal_file_path`, which took a `plan_targets.pkl` — those pickles no longer
  load). Project hydra run dirs interpolate `${task_source}`.
- **Every env knob is a constructor kwarg** listed in the env's config group
  (PushT: `shape`, `color`, `agent_color`, `goal_color`; PointMaze: `maze` as a
  preset or raw spec, `density_scale`, `damping_scale`; TwoRoom:
  `wall_location`, `door_location`), so `env.kwargs.shape=L` is a shape shift
  and an unknown knob is a `TypeError`. Image corruption is
  `make_env(name, corruption=...)` / the plan-level `corruption:` key.
- **Per-episode params ride on `reset`.** PushT and TwoRoom take their knobs as
  keyword-only `reset` arguments that override the constructor value for that
  episode; a knob left out reverts to it (TwoRoom accepts either knob alone). The dataset tuple's fourth element is that
  mapping, named `params`; the two-room loader's keys are `wall_location` /
  `door_location`. Goal sources pass the sampled trajectories' params into
  `reset`, and `TaskSpec` saves them (`params`).
- **The random task distribution is two samplers**: `sample_random_start_state(seed)`
  and `sample_random_goal_state(seed, start_state)` replace the fused
  `sample_random_init_goal_states`, so a task can couple the goal to the start
  (TwoRoom's other room, ManiSkill's goal marker) and a start can be sampled
  alone. The `random_state` task source composes them. Every env walks the
  legacy RNG stream, so the (start, goal) pair for a seed is unchanged. Both
  take the episode's reset knobs keyword-only where the distribution depends
  on them (TwoRoom samples across the episode's wall, without moving it), and
  the vector env passes each member's params, so `random_state` tasks follow
  the dataset's layouts as they did before the refactor.
- **One name per role in `agents` and `envs`.** `EpisodeLike` is gone: agents see
  `EpisodeView` (`BatchEpisode.view` is the full-batch view) and build
  `Context.from_view`. `PlannerLike` is gone: `PlannerAgent` takes a
  `BasePlanner`. `Adaptation` is an ABC with `NullAdaptation` as the explicit
  "no adaptation". The vector env's `_SubEnvView` is gone: `sub_env` returns
  the member env.
- **Run logging has one home**: `jepa_agent/logging.py` holds `RunLogger` (the
  `wandb.Run` slice this code uses), `NullRun` (logging off, spelled out), and
  `init_wandb`; the planners, the session, and the trainer import it from
  there instead of the trainer reaching into a planner module. Training also
  appends its local metrics to `metrics.train.jsonl` in every run directory.
- **`Feedback.rows` -> `episode_idx`**, on `Feedback`, `EpisodeView`,
  `BatchEpisode.step(actions, episode_idx=...)`, and `Goal.select`.
- **Reports read the episode ledger** (`planning/report.py` replaces
  `PlanEvaluator`): `BatchEpisode` records per-step `evaluate` metrics and,
  when built with `keep_env_stride_frames`, every simulator frame;
  `summarize` gives `success_rate` and `mean_<metric>` at the end of the reach
  block (the legacy `action_len` attribution; else the last executed step); `save_video` / `save_latents` render from the kept
  frames and the model's imagined rollout of the executed actions. Nothing is
  re-executed after an episode. Per-sample runs pool one weight per sample;
  their videos are named `output_final_s<i>_*.mp4`.
- ManiSkill dataset configs take `data_path` explicitly (no default collection
  name); the collection tests find collections through the `env_name` in each
  manifest.
- **World-model refactor (breaking).** `JEPAWorldModel` is now three core
  components under minimal contracts (`jepa_agent.models.base`) plus named
  heads and an objective:
  - One `Encoder` contract for visual backbones, vector encoders, and the
    fused observation encoder (`(b, t, ...) -> (b, t, num_tokens, emb_dim)`,
    `split(z) -> {Modality: view}`). `VisualProprioEncoder` replaces the
    separate `proprio_encoder` and the `ActionConditioner`; proprio fusion is
    `model.fusion: broadcast|token` (legacy `concat_dim` 1/0).
  - The `Predictor` owns `num_hist`/`num_pred` (now under `model.predictor`)
    and the action fusion; `z` no longer carries action dims and
    `predict(z, act)` takes raw actions.
  - Readouts are named `Head`s (`model/head@model.heads.<name>=...`):
    `VQVAEDecoder`/`TransposedConvDecoder`, and the pooling heads
    `AvgPoolHead`/`FlattenPoolHead`/`MLPPoolHead` that replace the encoders'
    `agg_type` heads. `wm.head(name, z)`, `wm.decode(z)`. A term naming a
    missing head, or a trainable head no term reads, fails at construction.
  - The training objective is a weighted sum of `Loss` terms in
    `jepa_agent.models.objectives` (was `training.losses`; config groups
    `model/objective`, `+model/loss@model.objective.losses.<name>=...`):
    `pred_mse` (`target: stop-grad|online` replaces `model/target`), `recon_mse` /
    `pred_recon_mse` (replace the in-model decoder losses; the VQ commitment
    term is gone), `var`/`covar` (VICReg), `curv(head=None|agg)` (curvature,
    `aggcos` = a pooling head). Every term uses the same fields (`head`,
    `source`, `modality`, `target`, `detach`); see `docs/design/objectives.md`.
    W&B metric names follow the term names.
  - Removed groups: `model/conditioning`, `model/target`, `model/regularizer`,
    `model/decoder`, `model/predictor=none` (a predictor is required).
    `DinoV2Encoder` is the plain DINO-WM encoder again (patch grid or CLS
    token, no projector); the temporal-straightening encoders are
    `ProjectedDinoV2Encoder(projector=ChannelProjector|GlobalProjector)` in
    `encoders/dino_projected.py`, selected by `model/encoder=dino_channel|dino_global`
    whose projector node is now `projector` (was the `projector` string plus
    `projector_config`). Saved configs of either format are normalized on load.
    Removed `DummyEncoder` / `DummyRepeatActionEncoder` and the `dummy`
    encoder, action-encoder, and proprio-encoder recipes: unused ablation
    knobs whose placeholder layer never received a gradient and broke DDP.
    `training.decoder_lr` feeds the `decoder` optimizer group.
  - DDP: `ChannelProjector` builds only the norm stack `norm_type` selects
    (the unused stack's parameters never received a gradient, so dino_channel
    models could not train on more than one GPU); checkpoints that carry both
    stacks still load. The trainer's decoder gate follows
    `decoder_start_epoch` only, so a frozen decoder keeps its loss terms.
    `train_encoder: false` freezes the visual encoder only; the proprio
    tokenizer follows `train_action_encoder`. The flags are applied by
    `build_jepa_wm` (which knows the encoder's layout) by setting
    `requires_grad`; `JEPAWorldModel` no longer takes them. Optimizer groups
    are config (`training.optimizers`: world-model attribute paths, a
    `torch.optim` class, an lr), heads included; the action and proprio
    tokenizers are separate groups (`action_encoder_lr`, `proprio_encoder_lr`),
    the decoder's is `decoder_lr`, `head_lr` and `objective_lr` are gone, and
    every trainable parameter must land in exactly one group. The head
    factory passes `projector_cfg` only to decoders that take it.
  - Consumers: `encode(obs)` (no actions), `rollout` returns the latent
    tensor, per-modality views come from `wm.encoder.split(z)`;
    `encoder.modalities` lists the views it returns, and a term naming any
    other stream fails at construction.
  - Checkpoint format v2 (components `encoder`, `action_encoder`, `predictor`,
    `heads`, `objective`); v1 checkpoints upgrade on load.

### Removed

- `ShiftSpec` and the shift dataclasses (`envs/shifts.py`),
  `SUPPORTED_SHIFT_AXES`, the `shift:` block of `plan.yaml`, and `build_shift`.
- `EpisodeLike`, `PlannerLike`, `_SubEnvView`, `Context.from_episode` (now `from_view`).
- `BaseEnvWrapper`, the episode's `EnvLike` protocol, `prepare`, `_prepare`,
  `step_multiple`, `eval_state`, `rollout`, `update_env`, and the env-side
  frame cache.
- `PlanEvaluator` (`planning/evaluator.py`) and the `final_eval/mean_visual_dist`,
  `mean_proprio_dist`, `mean_div_visual_emb`, `mean_div_proprio_emb` metrics,
  which existed to check the port against the reference evaluator's numbers.
- Rewards, dones, and infos from the env boundary (`step` returns frames and
  states).

### Fixed

- **Two-room planning from the dataset**: the released `wall_single` data stores
  wall and door locations as `(N, T, 1)`, so each task's layout reached the env
  as a one-element list and every two-room planning run with `task_source=dset`
  crashed at reset. The loader now returns them as scalars.

- PR message checks now inspect the template's top-level boxes, ignore task
  examples nested inside those boxes, and accept trailing spaces on Summary.
  The draft command preserves literal filenames with spaces or leading dashes,
  warns for both YAML extensions, and reports input errors without tracebacks.

- `plan_mpc planner=cem` (and `plan_gd`/`plan_cem` under the opposite swap)
  now builds the sub-planner with its own settings: the
  temporal-straightening plan configs re-pinned planner keys in `_self_`, so
  GD's `action_noise`/`sample_type`/`lr` survived a `planner=cem` group swap
  into `CEMPlanner.__init__` (a `TypeError`) and GD's `opt_steps: 100`
  silently replaced CEM's 10. The default arms compose exactly as before,
  and the `encode_start_once` re-run no longer needs `~planner.*` deletions.

### Added

- DM Control `reacher/hard`, `cartpole/swingup`, and `ball_in_cup/catch` as
  visual-state-goal environments: restorable qpos/qvel state, task-specific
  success criteria, dynamics shifts, Hydra env/dataset and
  temporal-straightening configs, an `envs-dmc` extra, and one random-policy
  collection script/loader. The collector appends resumable progress to
  `collection_progress.jsonl`. Reacher's native target is hidden.
- `docs/design/datasets.md`: the design for one trajectory-collection layout
  shared by every environment (manifest with explicit conventions, one loader
  over a per-env spec, one memory-mapped safetensors file per collection, states as
  the master with frames as a render cache for simulated envs, compressed
  masters above training resolution, and Hugging Face Hub publishing), with
  the migration order.
- OGBench evaluation envs behind `OGBenchAgentEnv`, one `OGBenchTask` per family
  (the wrapper delegates state/restore/eval/proprio/render to the task, no
  env-type branching); docs/envs/ogbench.md:
  - `PointMazeTask` — the five mmbench2 point mazes
    `ogbench_point_{arena,maze,bottleneck,circle,spiral}`, with the 9-dim
    `[xy, vel, goal, xy-goal, dist]/20` state and action-repeat 4 transcribed
    from mmbench2; success = agent within OGBench's 1.0 goal tolerance of the
    *bound goal state's* agent position (not the maze's own marker, so `dset`
    sub-goals are judged as shown; identical to the native criterion for expert
    `dset_final` and `random_state`). `bottleneck`/`circle`/`spiral`
    are a subclass of OGBench's `MazeEnv` over map and task tables in
    `envs/ogbench/tasks.py` (maps from mmbench2, MIT; arena/medium are OGBench's
    own). Loader (`data.envs.ogbench`) + converter (`data.envs.ogbench_convert`)
    reuse the ManiSkill collection layout; dataset/env configs for all five
    (`data_path` is passed explicitly, as for ManiSkill; the collection tests
    find collections through the manifest `env_name`).
  - `CubeTask` — `ogbench_cube_single` (manipspace `cube-single-v0`): 41-dim
    `qpos(21)+qvel(20)` state, `set_state` restore, 19-dim arm proprioception,
    5-dim action, action-repeat 1, native 0.04 m block-distance success (agrees
    with LeWM's own success flag on 99.95% of rows); frames from OGBench's
    `front_pixels` camera with the pixel-task purple gripper, which is how LeWM's
    `cube_single_expert` collection was rendered (mean abs pixel diff < 1).
    `data.envs.ogbench_cube_convert` converts that HDF5 file into the collection
    layout with the real 19-dim proprio (`expert` + `val-expert` splits); env and
    dataset configs. Evaluate with `task_source: dset_final` — an episode's own end
    state is the goal, so the block has to move.
  - the `envs-ogbench` extra (`ogbench`) and the `data-lewm` extra (`h5py`,
    `hdf5plugin`, for the cube file's blosc-compressed frames).
- The five remaining mmbench2 ManiSkill tasks as evaluation envs —
  `maniskill_pickbanana` (PickSingleYCB-v1 pinned to `011_banana`),
  `maniskill_pullcube`, `maniskill_pullcubetool`, `maniskill_reach` (mmbench2's
  own Reach-v1, vendored under MIT in `envs/maniskill/tasks.py`) and
  `maniskill_stackcube` — with state layouts, restore and success criteria
  transcribed from ManiSkill 3.0.1 / mmbench2 and pinned to the collections'
  live state columns (docs/envs/maniskill.md lists the two documented
  deviations: PullCubeTool's unobserved robot base, StackCube's unobserved
  cube velocity/grasp).
- `jepa_agent.data.envs.maniskill_convert`: converts raw mmbench2 ManiSkill
  regimes (TensorDict + PNG frame strips, `data-mmbench2` extra) into the
  collection layout the loader reads, one collection per task with the
  regimes and a held-out `val-*` tree as named splits; widths come from
  `TASKS` and are checked against the data before anything is written.
  Dataset configs for all eight tasks take the converted collection's `data_path`.
- ManiSkill3 tabletop tasks (PickCube / PokeCube / PushCube) as evaluation
  envs (`envs-maniskill` extra, `jepa_agent/envs/maniskill/`): lazy SAPIEN
  construction, state restore from the mmbench2 state layouts, and pure
  success criteria usable without a sim (docs/envs/maniskill.md). Dataset
  loader `jepa_agent/data/envs/maniskill.py` reads the mmbench2 `-full`
  collections in the temporal-straightening layout (outgoing actions;
  zero/noise padding sliced to the real per-task widths), with `env/` and
  `dataset/` config groups for all three tasks and
  `projects/temporal-straightening` ManiSkill arm configs
  (`maniskill`, `maniskill_straighten`).
- `save_latents` plan config (default true): gates the per-eval
  latent-trajectory `.npz` dump, so large planning sweeps can skip its extra
  encoder passes over the executed rollout.
- `task_source: dset_final` for planning evals: init is a sampled episode's
  first frame and the goal its last real frame (per-episode `get_seq_length`,
  never padding), so the planner's target and the env's native success
  criterion refer to the same end-of-episode state. `from_dset` keeps its
  fixed `goal_H`-ahead sub-goal.

### Fixed

- DM Control collection keeps MuJoCo's float64 state as the replay master and
  derives float32 proprioception separately, so restoring a stored midpoint
  reproduces the original trajectory suffix without precision loss.
- Training-time open-loop rollout evaluation accepts trajectories at the exact
  minimum length and raises a clear error when every trajectory is too short,
  instead of retrying forever.
- ManiSkill PushCube uses the controller mmbench2 collected it with:
  `pd_ee_delta_pose` (7d), not `pd_ee_delta_pos` (4d). The expert split drives
  all seven dims (saturating at ±1), so the loader had been slicing three real
  rotation dims off every push-cube action and the wrapper drove a different
  controller than the data. `ManiSkillDataset` now refuses a collection whose
  scripted (`expert`) split drives dims past the declared width, which would
  have caught this on first load; push-cube collections converted with
  `action_dims_real: 4` are rejected until reconverted, and push-cube models
  trained on sliced actions need retraining.
- `run_planning` no longer crashes loading non-JEPA checkpoints (e.g.
  tdmpc2): the dataset call falls back to `num_hist=1`/`num_pred=0` when the
  stored model config has no history window.
- The ManiSkill wrapper reproduces the mmbench2 collections exactly: frames
  come from the human render camera (bitwise-identical pixels, goal markers
  visible) and each wrapper step applies the action for 2 control steps —
  dataset episodes replay with bitwise-equal robot trajectories, so the env's
  time base matches the frames the world models train on.
- AdaJEPA's merged (contiguous) finetune aligns buffered segments to the rows
  they share before concatenating along time — under active-set planning a
  later segment covers only the still-live rows, which previously made a
  batched adaptive run with staggered success fail in `torch.cat`.
- PushT `eval_state` normalizes the goal−current angle difference to [−π, π)
  before the shortest-arc orientation check (a check inherited from upstream
  dino_wm). This only matters for random goals: `goal_source=random_state`
  draws unwrapped goal angles (`randn()*2π − π`), which previously made
  `min(d, 2π − d)` negative and the orientation check vacuously true. Goals
  were previously always sampled from the dataset (`goal_source=dset`), whose
  stored angles are wrapped to [0, 2π), so the bug was never exposed in any
  reported evaluation.
- `TrajSlicerDataset` skips episodes shorter than `num_frames * frameskip`
  with a warning (the guard previously compared against bare `num_frames`,
  admitting episodes that contributed zero windows), and logs an error when
  the dataset ends up with zero slices — training on one would run zero
  iterations yet still save checkpoints.
- `make_env` no longer requires `cv2` for non-PushT envs: the corruption
  wrapper imports it lazily inside the blur function (`jepa-agent[envs-maze]`
  installs previously failed at `make_env("point_maze")`).
- `DinoV2Encoder` finalizes `latent_ndim` in `__init__` for the global
  projector (1 when `pool_hw=1`), so `build_jepa_wm` sizes the predictor for
  the encoder's real tokens-per-frame; `JEPAWorldModel.predict` now rejects a
  runtime token count that disagrees with the predictor's sizing. Previously
  `latent_ndim` was only finalized inside `forward`, after the predictor was
  already sized: a fresh `dino_global` model got a predictor built for the
  full 196-token grid while the encoder emitted one token per frame, and the
  sliced causal mask silently degenerated to fully-visible attention (targets
  of all but the last history frame leak into the input).
- Point-maze rendering matches the dataset pixels (per-frame MSE ~25/255²,
  edge antialiasing only): the camera reproduces mujoco_py's offscreen
  convention (lookat = median static-geom position, distance = `stat.extent`,
  bottom-up image) instead of the default free camera (1.5× distance,
  upright). Planning evals feed env renders to encoders trained on dataset
  frames, so the mismatch silently cost point-maze evals ~40+ success points
  and hit straightened models hardest.
- `model/encoder=resnet_spatial` now encodes the temporal-straightening
  paper's actual "ResNet (scratch) 14×14×8" runs (`dim=8`, mlp aggregation
  head, `agg_out_dim=128`, per the released checkpoints' saved configs); the
  upstream repo's released `scratch_resnet_spatial.yaml` (dim=384,
  flatten/32) was a config-drift artifact and irreproducible.
- The temporal-straightening MPC protocol optimizes `objective=all`
  (upstream `plan_gd_mpc.yaml`); `plan_mpc.yaml` composed the open-loop
  terminal-only default.

### Changed

- The agent loop is three verbs: `agent.act(episode)` → `episode.step(actions)`
  → `agent.adapt(feedback)`. `BatchEpisode` now binds the prepared env, the
  `ActionSpaceSpec`, and the replan budget (`budget_replans`,
  `budget_fs_actions` — formerly `capacity_fs_actions`), and `step` is the
  one way to advance: it masks done rows to the env no-op, converts currency,
  steps the env, and records, atomically — stepping without recording (or
  forgetting to mask) is no longer expressible. `Feedback` becomes the
  transition record: the env's response plus the `executed` block the episode
  fills in, so
  `BaseAgent.adapt` / `Adaptation.on_feedback` take just the feedback
  (`on_feedback(executed, feedback)` → `on_feedback(feedback)`); AdaJEPA reads
  `feedback.executed`. `run_episode`'s signature and every metric are
  unchanged.
- Active-set planning: the driver hands `agent.act` the episode's live rows
  (`episode.active`, an `EpisodeView` with the same read surface restricted
  to `rows = where(~done)`), and `episode.step(actions, rows)` scatters those
  rows' actions into the lockstep block with the env no-op elsewhere — a
  finished row is never planned for, so per-replan planning cost tracks the
  number of unfinished episodes instead of `max_replans × B`.
  `ActionSpaceSpec.mask_done` is retired (the scatter is the mask).
  `PlannerAgent`'s warm-start memo is kept for the full batch and indexed by
  the rows in view, and the goal it plans toward is `Goal.select(rows)` (new:
  `ObsGoal` indexes its obs, batch-free goals return themselves); `Feedback` carries `rows` and covers the live rows only,
  so adaptation no longer trains on parked rows' no-op transitions (the
  batch-1 paper protocol is unaffected). Each replan's log entry records
  `t_act_s` and `n_active`. Executed actions and success metrics are
  unchanged up to GPU float noise from the smaller planning batch.
- Planning evaluation runs through the agent loop; the MPC planner classes
  are retired. `PlanningSession` binds each episode on the goal-conditioned
  env (`prepare`) and drives `run_episode` directly — the env steps forward
  incrementally instead of being re-simulated from the start every replan
  (O(T) env steps instead of O(T²)), and one closing `env.rollout` inside
  the evaluator produces the final metrics, plots, and videos.
  `MPCPlanner`/`AdaJEPAMPCPlanner` are gone (MPC is the agent loop, not a
  planner class; retirement gated on bitwise parity with the legacy loop —
  actions, adapted weights, per-iteration losses — on uncorrupted cells,
  including a cluster re-run of a real eval cell). GD/CEM implement the
  `PlannerLike` seam natively (`plan(context, goal, warm_start, step)`) as
  pure optimizers — world model + objective + `ActionSpaceSpec`, no
  evaluator, no env access; `planner.eval_every` is removed (per-opt-step
  env evals and their early termination are gone; open-loop protocols that
  used it now run their full `opt_steps` — a deliberate protocol change,
  noted in `configs/planner/cem.yaml`). AdaJEPA's
  test-time adaptation is the composable `AdaJEPAAdaptation` strategy in
  `jepa_agent.agents.adajepa` (with `AdaJEPATrainer`, which moves there from
  `planning/adajepa/`). Config surface: a new `agent` group
  (`agent=planner|adajepa`) carries the loop cadence and the adaptation
  block (`agent.adapt.*`, formerly `planner.adapt.*`); the `planner` group
  is flat GD/CEM only (`mpc_gd`/`mpc_cem`/`adajepa_gd`/`adajepa_cem` configs
  are gone — closed-loop = `agent` + `max_replans`, the AdaJEPA arm =
  `agent=adajepa`); env-step config keys are unit-tagged (`planner.horizon`
  -> `planner.horizon_env_steps`, null = plan the full `goal_H`;
  `planner.n_taken_actions` -> `agent.n_taken_env_steps`, null = execute the
  full planned horizon; `planner.max_iter` -> the plan-level `max_replans`,
  1 = open-loop). Behavioral notes: success is detected at every env
  step within an executed block and disclosed per step (legacy replay scored
  block ends only, so a reach-then-leave inside a block now counts);
  `fs_actions_to_success` keeps the legacy block-end attribution while the
  new `env_steps_to_success` records the exact reach step, and videos/plots
  stop at the reached frame instead of the block end; per-replan comparison videos
  are no longer rendered (the final video covers the episode; per-replan
  decoder frames under evolving adapted weights are not post-hoc
  recoverable); per-iteration records keep their legacy file formats and key
  names (`per_iter_logs.json`, `adajepa_losses.csv`, `mpc/success_rate` —
  kept deliberately) minus the `t_plan_s` field.
- `PushTAgentEnv` composes its gymnasium sim (`.sim`) instead of inheriting
  it, retiring the `step = BaseEnvWrapper.step` MRO pin; the gymnasium ids
  (`jepa_agent/PushT-v0`, `jepa_agent/PushObj-v0`) now expose the raw
  `PushTEnv`, and the async vectorizer's worker shim adapts `AgentEnv`s to
  the gymnasium surface (spaces read from the composed sim). Sim attributes
  move accordingly (`env.shape` -> `env.sim.shape`, etc.).
- Package layout consolidation: planners move to `jepa_agent.planning.planners`
  (`base`/`gd`/`cem`/`mpc` + `adajepa/`, config `_target_`s updated);
  `planning/goals.py` is renamed `planning/tasks.py` (it samples the eval task
  set; public names unchanged) and `make_pusht_stats_stub` moves next to the
  PushT stats in `data/envs/pusht.py`; `build_optimizers`, `MetricAccumulator`,
  and `init_wandb` fold into `training/trainer.py`; the plot helpers fold into
  `training/evals.py`; the `utils` package dissolves — trajectory-dict helpers
  move to `jepa_agent.data.trajdict`, `seed_everything` to
  `jepa_agent.training` (dead `cfg_to_dict` removed).
- Naming: the JEPA world model is `jepa_wm` — "world model" is the category
  once a second family exists. `models/world_model.py` -> `models/jepa_wm.py`
  (`WorldModel` -> `JEPAWorldModel`, `build_world_model` -> `build_jepa_wm`,
  `load_world_model` -> `load_jepa_wm`, config `model=world_model` ->
  `model=jepa_wm`; checkpoints unaffected). The action/proprio tokenizers are
  encoders and move to `models/encoders/vector.py` (package re-exports and
  config `_target_`s unchanged). `agents/planner.py` ->
  `agents/planning_agent.py` (it holds `PlannerAgent`/`PlannerLike`, not a
  planner).

### Fixed

- Train/val split integrity: `TrajSlicerDataset`'s fast frame/proprio paths
  reached a `TrajSubset`'s parent dataset with unmapped indices, so under a
  random split the val slicer silently read training episodes. Fixed by
  mapping through subset indices before any fast path; val losses on
  affected datasets (point_maze, tworoom) will rise honestly, and runs
  trained before the fix saw a different effective train split.
- Resuming a training run now completes `training.epochs` as a total budget
  instead of training that many more epochs per resume (a requeued job
  previously overshot its budget on every preemption).
- Oversized planner warm starts (e.g. `debug_dset_init` goal-length
  gt_actions) are clamped to the planner horizon instead of stretching the
  GD plan / crashing CEM; short episodes in per-sample plan assembly are
  padded with the env no-op action instead of normalized zeros (which
  denormalize to the mean action).

### Added

- `jepa_agent.agents`: the agent interface (design PR — interfaces only, the
  existing planners remain the production path). Agents are verbs
  (`reset`/`act`/`adapt`/`should_stop`); `run_episode` is the stateless driver
  alternating them with a goal-conditioned env, holding loop state in an
  explicit `BatchEpisode` (cursor-written preallocated buffers, fs-stride obs
  retention, sticky done) that `act(episode)` reads; format-open `Goal` types
  (`ObsGoal`, `TextGoal`); `Adaptation` as the composable test-time-learning
  strategy behind the `adapt` verb; `PlannerAgent` (typed `PlannerLike` seam,
  `Context` conditioning) driving any flat planner; and
  `jepa_agent.agents.action_space.ActionSpaceSpec` as the single model↔env action
  converter. Design: `docs/design/agents.md`.
- `jepa_agent.envs`: the goal-conditioned episode surface — `prepare(seed,
  init_state, goal=None)` binds the episode triple (env-side goal is
  format-open) and `step(env_actions) -> Feedback` steps incrementally,
  returning obs frames plus per-env-step success verdicts; states, rewards,
  and infos never leave the env.
- `jepa_agent.training.metrics`: image-quality metrics (`eval_images` — l1/mse/psnr/ssim/
  lpips) on `[-1, 1]` frame batches, replacing the never-copied vendored
  lpipsPyTorch/Inria code with pip `lpips` (model cached per net+device) and
  scikit-image PSNR/SSIM. Requires the `[eval]` extra.

- `docs/cluster.md` + `scripts/slurm/env.example.sh`: the SLURM/Apptainer/uv
  contract — setup, single/array submit examples, required variables with
  failure symptoms. The image provides FFmpeg/OSMesa (decode bitwise-identical
  to FFmpeg 7); only jemalloc is preloaded. All run docs point at this flow.

- `jepa_agent.envs.tworoom`: the two-room dot env (DINO-WM "wall"), recovered
  complete from upstream; layout shift moves the wall/door
  (`LayoutShift.wall_location`/`door_location`), per-sample layouts via
  `update_env`. `envs-tworoom` extra.
- `jepa_agent.envs.pointmaze`: the D4RL maze2d point mass rebuilt on
  `mujoco>=3.2` (no `mujoco_py`/`d4rl`/`gym`); maze presets by name, layout
  shift swaps the maze spec, dynamics shift scales density/damping at MJCF
  build time. `envs-maze` extra; CI renders through OSMesa.
- `jepa_agent.data.envs`: per-environment dataset loaders grouped in a
  subpackage (`pusht`, `tworoom`, `point_maze`); generic machinery stays at
  `jepa_agent.data`.
- `jepa_agent.planning.runner`: shared `run_planning` glue (checkpoint -> env
  under shift -> session) behind every project's `plan.py`; builds all four
  shift axes from config and honors `env.sync_only` for envs without a
  gymnasium surface.
- `projects/temporal-straightening`: entry points and paper configs — baseline
  vs `--config-name=straighten` (curvature at 1e-1, `cos`/`aggcos` per
  encoder), and the three planning protocols (open-loop GD/CEM, MPC+GD) over
  point_maze/point_maze_medium/tworoom/pusht.
- `docs/envs/`: one doc per environment (pusht, tworoom, pointmaze) — state
  and action layout, shift axes, dataset, and the success criterion as a
  science constant, pinned by `TestSuccessCriterion` boundary suites in each
  env's test file.
- `docs/design/world-model.md`: architecture design doc (component composition,
  the three strategy interfaces and how to extend each, checkpoint schema,
  env-suite adapter pattern, wandb conventions, reproducibility notes).
- `jepa_agent.training`: `Trainer` (accelerate-based epoch loop with the
  original per-component optimizer step gating and `decoder_start_epoch`;
  DDP via `accelerate launch`, no SLURM plumbing in code), per-component
  `build_optimizers`, latent error evals + open-loop rollout evaluation,
  `MetricAccumulator`, and config-driven `init_wandb` (``wandb.mode: disabled``
  never imports wandb). Checkpoints save/resume through the v1 schema,
  including all four optimizer states.
- Config groups `env/{pusht,pushobj}`, `dataset/pusht`,
  `planner/{gd,cem,mpc_gd,mpc_cem,adajepa_gd,adajepa_cem}`,
  `objective/{last,all,staged}`, `training/default`, and the `train`/`plan`
  roots.
- `projects/adajepa`: `train.py`/`plan.py` entry points and paper configs
  (frozen and test-time-adaptation arms), composing the packaged config tree
  via `pkg://jepa_agent.configs`.
- `jepa_agent.planning`: planners (`GDPlanner`, `CEMPlanner`, `MPCPlanner` with a
  clean `_target_`-based sub-planner config — no more in-place config mutation),
  planning objectives (`last`/`all`/`staged` registry), `PlanEvaluator`
  (side-by-side world-model/env rollouts, plots, videos), goal sources
  (`dset`/`random_action`/`random_state`/`file`/`segments` registry), and
  `PlanningSession` wiring it all together (roadmap phase 3).
- `jepa_agent.agents.adajepa`: test-time adaptation — `AdaJEPATrainer` (sharing
  `prediction_loss` with training; the adapted parameter subsets are an
  adaptation-side config choice, `select_params` modes, never a component
  method) and the `AdaJEPAAdaptation` strategy with `recent<N>`/`hard<N>`
  replay buffers and the `finetune_every` cadence.
- `jepa_agent.models.checkpoint`: state-dict-only checkpoint schema v1
  (`torch.load(weights_only=True)`-safe) with per-component payloads, optimizer
  states, and a config snapshot for rebuild-on-load.
- `jepa_agent.envs.pusht`: the PushT/PushObj environment (physics preserved
  verbatim) with shape/visual shift support; env-boundary `CorruptionWrapper`
  (blur/salt-and-pepper/darken) driven by `ShiftSpec.visual.corruption`; env
  registry with `make_env` plus gymnasium ids `jepa_agent/PushT-v0`,
  `jepa_agent/PushObj-v0`.
- `jepa_agent.envs.vector`: `VectorAgentEnv` protocol with `SyncVectorAgentEnv`
  (per-sample `sub_env` views) and subprocess `AsyncVectorAgentEnv` built on
  gymnasium.
- `jepa_agent.data`: trajectory datasets (`TrajDataset`, `TrajSlicerDataset`,
  train/val splitting), the PushT dataset with public normalization stats, and
  torchcodec-backed `video_io.read_frames`.
- Hydra config groups `model/**` (encoder, predictor, decoder, action/proprio
  encoders, conditioning, target, regularizer) composed via
  `build_world_model`; proprio and regularizers are ablatable from the CLI.
- `jepa_agent.models`: world-model components (roadmap phase 2) — encoders
  (DINOv2, resnet18, from-scratch resnets, dummy), causal `ViTPredictor`
  (device-agnostic causal mask; multiple instances per process now work),
  decoders (VQVAE, transposed-conv), action/proprio tokenizers, and the
  `WorldModel` composition with a `build_world_model` factory.
- `jepa_agent.models.conditioning`: swappable `ActionConditioner` strategies
  (`TokenConcat`/`FeatureConcat`, the legacy `concat_dim` 0/1); proprio is
  optional end to end.
- `jepa_agent.training.losses`: shared `prediction_loss`, swappable target
  strategies (`StopGradTarget`/`OnlineTarget`; EMA-ready interface), and
  pluggable regularizers (`VICReg`, `Curvature`) composed as a config-driven
  dict — under `training` because they are the training objectives (test-time
  adaptation shares them: TTA is training at test time); the `training`
  package imports its trainer lazily so the losses stay light for models and
  eval-time imports.
- `jepa_agent.data`: `Preprocessor` and `default_transform`.
- `jepa_agent.utils`: trajectory-dict helpers, `seed_everything`, `cfg_to_dict`.
- Packaging extras `envs-pusht`, `train`, `eval`, `all`; new `test-extras` CI job
  running the full-dependency test tier.
- `jepa_agent.envs.core`: the `AgentEnv` protocol, `ShiftSpec` distribution-shift
  API, `EvalResult`, `BaseEnvWrapper`, and `stack_obs_dicts` (roadmap phase 1).
- Repository scaffold: src-layout package with packaged hydra configs, tiered test
  setup, CI gates (lint/types/test/lock/gitleaks), pre-commit hooks, branch
  protection script, and governance docs.

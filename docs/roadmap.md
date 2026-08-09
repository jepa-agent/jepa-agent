# Roadmap

Engineering migration plan for consolidating the lab's JEPA embodied-agent stack.
Each phase lands through normal PRs; check items off as they merge. The public
[adajepa](https://github.com/agentic-learning-ai-lab/adajepa) repo remains the frozen
reproduction artifact for its paper — this repo modernizes rather than mirrors it.

## Phase 0 — Scaffold ✅

Package skeleton, CI gates, pre-commit, branch protection, governance docs.

## Phase 1 — Environments

- [x] `jepa_agent/envs/core.py`: `AgentEnv` Protocol, `BaseEnvWrapper` ABC, typed
      `ShiftSpec` (design: [docs/design/envs.md](design/envs.md))
- [x] Port PushT/PushObj (pymunk — no MuJoCo, physics ported verbatim);
      `[envs-pusht]` extra; sensor-level `CorruptionWrapper` at the env boundary
- [x] Port point_maze / point_maze_medium from `mujoco_py`+`d4rl` to
      `mujoco>=3.2` (direct MJCF generation; dynamics-shift knobs at build
      time); `[envs-maze]` extra. diverse_maze (per-episode layouts) still open.
- [x] Port the two-room (wall) env — recovered complete from DINO-WM upstream
      (the lab forks were missing its data module); `[envs-tworoom]` extra
- [x] Replace the vendored tianshou vector env (~1k LOC): `VectorAgentEnv`
      Protocol with `SyncVectorAgentEnv` (per-sample `sub_env` views) and
      `AsyncVectorAgentEnv` over gymnasium with an index-slicing worker shim
- [x] `env`-tier tests in CI (via the `test-extras` job, `SDL_VIDEODRIVER=dummy`);
      MuJoCo/osmesa setup and the nightly `slow` workflow land with the mazes
- [ ] Port validation: fresh training + planning runs as integration checks
      (released-checkpoint success-rate parity was descoped along with the
      checkpoint converter — the public adajepa repo remains the reproduction
      artifact)
- [x] Preserve upstream MIT notices on ported files (DINO-WM lineage)

Out of scope: the wall env (upstream release is broken — missing data module;
recover from PLDM only when someone needs it) and the deformable/FleX env
(requires an unmaintained custom NVIDIA FleX build; revisit only with a concrete
paper need).

## Phase 2 — Models and data

- [x] Encoders (DINOv2 hub, ResNet variants), ViTPredictor, decoders
      (VQVAE, transposed-conv), world-model composition with swappable
      conditioning/target/regularizer strategies
      (design: [docs/design/world-model.md](design/world-model.md)),
      proprio/action tokenizers; proprio fully ablatable
- [x] `TrajDataset` / `TrajSlicerDataset` and the PushT loader; `decord`
      (unmaintained) replaced with torchcodec behind `data/video_io.py`
- [x] Checkpoint policy: **state_dicts + config only — never pickled modules**
      (format v1 in `jepa_agent/checkpoint.py`)
- [ ] Image metrics (pip `lpips` + scikit-image SSIM/PSNR) — descoped from the
      port PR; vendored `transformations.py`/lpipsPyTorch/R3M were dropped with
      the wall/deformable envs and must never be copied (license)

## Phase 3 — Planning and evaluation

- [x] `BasePlanner` ABC; GD, CEM, and MPC planners; objective and goal-source
      registries; `PlanningSession`
- [x] Test-time adaptation (AdaJEPA) as a planner component, sharing the
      training prediction loss and `tta_parameters()` accessors
- [x] `PlanEvaluator`: world-model vs. simulator rollouts, success metrics,
      comparison videos; `[eval]` extra

## Phase 4 — Training and cluster

- [x] Trainer (decomposed from the 900-LOC monolith), `accelerate` bf16,
      per-module optimizers; `projects/adajepa` entry points
- [ ] submitit eval-jobs-during-training (`Trainer.save_ckpt` is the hook point)
- [ ] Committed launchers under `scripts/torch/` for the lab SLURM accounts and
      the workstation
- [ ] Per-run code snapshotting (`git archive HEAD` → project space, jobs run from
      the snapshot) — enforces "don't edit code after launching"

## Phase 5 — Artifact distribution

- [ ] Hub-hosted datasets and checkpoints with `snapshot_download` loaders;
      retire manual Drive links

## Ongoing

- Consolidate other ongoing lab research onto `proj/<name>` branches of the `-dev`
  mirror as it matures toward release.
- Robot deployment: a real-robot interface implements the same `AgentEnv` Protocol;
  no code until hardware plans are concrete.

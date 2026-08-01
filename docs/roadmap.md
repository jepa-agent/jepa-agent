# Roadmap

Engineering migration plan for consolidating the lab's JEPA embodied-agent stack.
Each phase lands through normal PRs; check items off as they merge. The public
[adajepa](https://github.com/agentic-learning-ai-lab/adajepa) repo remains the frozen
reproduction artifact for its paper — this repo modernizes rather than mirrors it.

## Phase 0 — Scaffold ✅

Package skeleton, CI gates, pre-commit, branch protection, governance docs.

## Phase 1 — Environments

- [ ] `jepa_agent/envs/core.py`: `AgentEnv` Protocol, `BaseEnvWrapper` ABC, typed
      `ShiftSpec` (design: [docs/design/envs.md](design/envs.md))
- [ ] Port PushT/PushObj (pymunk — no MuJoCo, physics reproduces exactly);
      `[envs-pusht]` extra
- [ ] Port point_maze / point_maze_medium / diverse_maze from `mujoco_py`+`d4rl` to
      Gymnasium + `mujoco>=3.2`; runtime MJCF generation via `mujoco.MjSpec`;
      `[envs-maze]` extra
- [ ] Replace the vendored tianshou vector env (~1k LOC) with
      `gymnasium.vector.AsyncVectorEnv` + `call()` for wrapper methods
- [ ] `env`-tier tests in CI (`MUJOCO_GL=osmesa`, apt `libosmesa6-dev`); nightly
      `schedule:` workflow for the `slow` tier
- [ ] Port validation: run released adajepa checkpoints, compare planning success
      rates old vs. new envs
- [ ] Preserve upstream MIT notices on ported files (DINO-WM lineage)

Out of scope: the wall env (upstream release is broken — missing data module;
recover from PLDM only when someone needs it) and the deformable/FleX env
(requires an unmaintained custom NVIDIA FleX build; revisit only with a concrete
paper need).

## Phase 2 — Models and data

- [ ] Encoders (DINOv2 hub, ResNet variants, ViT), ViTPredictor, decoders
      (VQVAE, transposed-conv), world-model composition, proprio/action tokenizers
- [ ] `TrajDataset` / `TrajSlicerDataset` and per-env loaders; replace `decord`
      (unmaintained) with maintained video IO
- [ ] Checkpoint policy: **state_dicts + config only — never pickled modules**
- [ ] Replace vendored `transformations.py` with `scipy.spatial.transform` and
      vendored lpipsPyTorch with pip `lpips`; drop or isolate vendored R3M

## Phase 3 — Planning and evaluation

- [ ] `BasePlanner` ABC; GD, CEM, and MPC planners; objectives
- [ ] Test-time adaptation (AdaJEPA) as a planner component
- [ ] `PlanEvaluator`: world-model vs. simulator rollouts, success metrics,
      comparison videos; `[eval]` extra

## Phase 4 — Training and cluster

- [ ] Trainer (decomposed from the 900-LOC monolith), `accelerate` bf16,
      per-module optimizers, submitit eval-jobs-during-training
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

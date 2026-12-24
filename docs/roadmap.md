# Roadmap

Engineering migration plan for consolidating the lab's JEPA embodied-agent stack.
Each phase lands through normal PRs; check items off as they merge. The public
[adajepa](https://github.com/agentic-learning-ai-lab/adajepa) repo remains the frozen
reproduction artifact for its paper — this repo modernizes rather than mirrors it.

## Phase 0 — Scaffold ✅

Package skeleton, CI gates, pre-commit, branch protection, governance docs.

## Phase 1 — Environments

- [x] `jepa_agent/envs/core.py`: the `AgentEnv` ABC (`bind_goal` / `reset` / `step` /
      `evaluate`) and its `VectorAgentEnv` mirror (design: [docs/design/envs.md](design/envs.md))
- [x] Port PushT/PushObj (pymunk — no MuJoCo, physics reproduces exactly);
      `[envs-pusht]` extra
      [also: sensor-level `CorruptionWrapper` installed at the env boundary]
- [x] `jepa_agent.make`: the gymnasium view of any `AgentEnv` (`GymEnv`, one
      episode at a time, tasks from the env's samplers or a `TaskSpec`), with
      the public names reachable from `import jepa_agent` (#112)
- [ ] Port point_maze / point_maze_medium / diverse_maze from `mujoco_py`+`d4rl` to
      Gymnasium + `mujoco>=3.2`; runtime MJCF generation via `mujoco.MjSpec`;
      `[envs-maze]` extra
      [point_maze and point_maze_medium done; diverse_maze (per-episode
      layouts) still open]
- [x] Port the mmbench2 ManiSkill3 tabletop tasks (8: pick/poke/push/pull cube,
      pull-cube-tool, pick-banana, reach, stack-cube) as evaluation envs, with a
      raw-collection converter and dataset loader; `[envs-maniskill]` extra
      [state layouts, restore and success criteria transcribed from ManiSkill
      3.0.1 / mmbench2 and verified by a bitwise expert-replay test;
      docs/envs/maniskill.md]
- [x] Port Meta-World MT50 (all 50 v3 tasks) as evaluation envs on the `AgentEnv`
      contract; one `MetaworldTask` over the uniform obs, success = the task's own
      native `info["success"]` flag carried in the state; `[envs-metaworld]` extra;
      docs/envs/metaworld.md. Data collector (`data/envs/metaworld/collect.py`,
      sim-backed scripted-oracle) and sim-free loader (`data/envs/metaworld/loader.py`) are
      included, split like ManiSkill; migrating them onto the shared collection layout
      (`data/collection.py`, #35) is the follow-up.
- [x] OGBench evaluation envs: the five mmbench2 point mazes (arena, medium,
      bottleneck, circle, spiral) and cube-single, with the mmbench2 and LeWM
      collection converters; `[envs-ogbench]` extra
      [maze variants as a subclass over OGBench's MazeEnv; cube frames match
      LeWM's collection; docs/envs/ogbench.md]
- [x] Replace the vendored tianshou vector env (~1k LOC) with
      `gymnasium.vector.AsyncVectorEnv` + `call()` for wrapper methods
      [as `VectorAgentEnv` Protocol: `SyncVectorAgentEnv` with per-sample
      `sub_env` views + `AsyncVectorAgentEnv` over gymnasium with an
      index-slicing worker shim]
- [x] `env`-tier tests in CI (`MUJOCO_GL=osmesa`, apt `libosmesa6-dev`); nightly
      `schedule:` workflow for the `slow` tier
      [env tier runs in the `test-extras` CI job; the nightly `slow` workflow is
      `.github/workflows/nightly.yml`]
- [ ] Port validation: run released adajepa checkpoints, compare planning success
      rates old vs. new envs
      [checkpoint converter was descoped, so released-checkpoint parity is
      out; validated instead by a fresh training + planning reproduction —
      [projects/adajepa/reproduction.md](../projects/adajepa/reproduction.md)]
- [x] Preserve upstream MIT notices on ported files (DINO-WM lineage)
- [x] Add DM Control `reacher/hard`, `cartpole/swingup`, and
      `ball_in_cup/catch` as visual-state-goal environments, with clean
      qpos/qvel state, deterministic collection, and an `[envs-dmc]` extra
      ([docs/envs/dmc.md](envs/dmc.md))

Out of scope: the wall env (upstream release is broken — missing data module;
recover from PLDM only when someone needs it) and the deformable/FleX env
(requires an unmaintained custom NVIDIA FleX build; revisit only with a concrete
paper need).
[update: the wall (two-room) env was since recovered complete from DINO-WM
upstream and ported — `envs-tworoom` extra]
[update: the deformable rope env was since ported onto Isaac Lab 3.0 with Newton instead of
FleX, which removes the custom-build blocker entirely — the kit-less stack is
pip-installable and uses a planar capsule chain with a Franka asset.
Franka FR3 + stick tool, `envs-isaaclab` extra, docs/envs/rope.md, registry name
`isaaclab_rope`. The engine, arm, IK and cameras live in `envs/isaaclab/` and the
rope is one object plugged into them, so the next scene on this arm reuses the
plumbing. **Next: the granular env (#37)** — per-step arm actions with the arm
in the state, built on the same `IsaacLabScene`. The cloth FleX scene remains
unported.]

## Phase 2 — Models and data

- [x] Encoders (DINOv2 hub, ResNet variants, ViT), ViTPredictor, decoders
      (VQVAE, transposed-conv), world-model composition, proprio/action tokenizers
      [done except adajepa's standalone ViT encoder — dead code, dropped (LeWM's
      `ViTEncoder` came later);
      composition is one Encoder/Predictor/Head contract each plus a
      weighted-sum objective of loss terms,
      see [docs/design/world-model.md](design/world-model.md); proprio fully
      ablatable]
- [x] `TrajDataset` / `TrajSlicerDataset` and per-env loaders; replace `decord`
      (unmaintained) with maintained video IO
      [torchcodec behind `data/video_io.py`; per-env loaders under
      `data/envs/`]
- [x] One collection layout for every env: LeRobot v3.0, one dataset per
      split (#114) — every loader reads it and nothing else, the collectors
      write it, and the legacy readers are gone
      [`jepa_agent/data/lerobot.py`, [docs/design/datasets.md](design/datasets.md)
      "What exists now"; one memory-mapped file per collection is not built]
- [x] Checkpoint policy: **state_dicts + config only — never pickled modules**
      [format v1 in `jepa_agent/models/checkpoint.py`]
- [x] A second world-model family on the same contracts: TD-MPC2
      (`models/tdmpc2`, `train_tdmpc2`, `planner=mppi`), checkpoint kinds, and
      the decoder probe for any `WorldModel`
      [`projects/tdmpc2/README.md`; the MPPI model surface becomes a Protocol
      next to `WorldModel`, and `objective_fn` leaves `BasePlanner`, when a
      second value-based family arrives — see "Consumer contracts" in
      [docs/design/world-model.md](design/world-model.md)]
- [x] LeWM support (#116): `model=lewm` / `training=lewm` — a from-scratch ViT
      encoder, the AdaLN-zero predictor and per-frame SIGReg, trained on our
      PushT, two-room and point-maze data
      [`projects/lewm/README.md`, results in `projects/lewm/reproduction.md`]
- [x] Replace vendored `transformations.py` with `scipy.spatial.transform` and
      vendored lpipsPyTorch with pip `lpips`; drop or isolate vendored R3M
      [`transformations.py` became moot (deformable env descoped) and R3M was
      dropped; `jepa_agent/training/metrics.py` provides `eval_images` (l1/mse/psnr/
      ssim/lpips) via pip `lpips` with a cached model instance + scikit-image
      PSNR/SSIM — the Inria-licensed vendored code was never copied]

## Phase 3 — Planning and evaluation

- [x] `BasePlanner` ABC; GD, CEM, and MPC planners; objectives
      [plus goal-source/objective registries, eval-task sampling
      (`planning/tasks.py`), and `PlanningSession`; planners live under
      `planning/planners/` as pure optimizers behind `BasePlanner`
      (wm + objective + action_spec — no env access); MPC is no longer a planner
      class — the session drives the agent loop (`run_episode`,
      docs/design/agents.md); the legacy MPC classes were retired after the
      migration's bitwise parity gates (in-repo + cluster re-run) passed]
- [x] Test-time adaptation (AdaJEPA) as a planner component
      [shares the training `prediction_mse`; parameter subsets are an
      adaptation-side config choice (`select_params` modes via
      `agent.adapt.*`), never a component method; now composed into agents
      as the `AdaJEPAAdaptation` strategy, not welded to a planner]
- [x] `planning/report.py`: success and metrics from the episode ledger,
      simulator-vs-decoder comparison videos; `[eval]` extra
- [ ] Planning logging and eval reporting (#31): clean up the sinks (log once
      through `RunLogger`, per-replan reporting into `report.py`), then log
      artifacts to the run, one per-episode eval table joined to
      `task_spec.npz`, and richer videos (decoder-free, whole episode, replan
      marks, chosen rows)

## Phase 4 — Training and cluster

- [ ] Trainer (decomposed from the 900-LOC monolith), `accelerate` bf16,
      per-module optimizers, submitit eval-jobs-during-training
      [trainer/accelerate/per-module optimizers done; submitit
      eval-jobs-during-training still open — in practice superseded by
      dependency-gated SLURM eval arrays (`--dependency=afterok` +
      `run_array.sbatch`)]
- [x] `scripts/slurm/submit`: one command for Slurm + Apptainer jobs and sweeps;
      it pulls the pinned image and syncs the venv in a CPU prep job when stale
      [docs/cluster.md](cluster.md)
- [x] `bin/ja`: one entry point for the launcher, Hub data, benchmarks and
      setup checks (`ja submit`, `ja data`, `ja bench`, `ja doctor`); it finds
      the checkout from its own path, so a PATH symlink works
- [x] `ja bench` (#76): reproducible planning benchmarks — a suite spec pins
      the entry, config, dataset, tasks and checkpoint (digest-verified at
      submit and again when each task starts), one submitted array per run (a
      task per eval seed), a versioned record with the execution provenance its
      task stamped, and a strict table (mean ± sample SD over seeds; missing,
      duplicate and non-finite runs and each metric's gaps — the seeds whose
      record lacks the metric — listed, never averaged; baselines give deltas
      and regression flags)
      [benchmark v0 is one matrix, `projects/ja-benchmark-v0/suites`, that `ja bench expand`
      turns into 250 pinned suites (projects/ja-benchmark-v0). Clean snapshots for runs
      and weekly scheduling are the follow-up]
- [x] The cluster base image built by CI as an OCI image per CUDA variant,
      checked under Docker and Apptainer, and published on GHCR
      (`containers/Dockerfile`, `build-image.yml`; docs/cluster.md "Container image")
- [ ] Per-run code snapshotting (`git archive HEAD` → project space, jobs run from
      the snapshot) — enforces "don't edit code after launching"

## Phase 5 — Artifact distribution

- [ ] Hub-hosted datasets with `snapshot_download` loaders; retire manual
      Drive links
      [loaders resolve `hf://<org>/<name>@<rev>` paths, and
      `ja data` (`python -m jepa_agent.hub`) fetches or publishes a collection
      with a checksum file (`jepa_agent/hub.py`). The v0 suites pin public Hub data
      under `jepa-agent`, including the maze collections in `jepa-agent/ja-benchmark`.
      Cube and Reacher still read local LeWM collections.]
- [x] Trained models on the Hub (#84): `model.safetensors` + `config.json`
      exports (`jepa_agent/models/export.py`, trainer `training.export_weights`)
      publish to model repos — `ja model push` uploads the export's two files
      and a generated card, nothing else, no local path in any of them — and
      load back by reference, `load_jepa_wm("hf://<org>/<name>@<rev>")`,
      digest-verified like a fetch

## Ongoing

- Bring other lab research into `projects/` as its papers are published.
- Robot deployment: a real-robot interface implements the same `AgentEnv` Protocol;
  no code until hardware plans are concrete.

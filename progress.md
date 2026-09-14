# Progress Log

## Session 1 — 2026-09-12

### Done
- Cut branch `hongyu/newton-rope` from `origin/refactor/env`.
- Cloned DINO-WM (`/tmp/dino_wm_ref`, sparse: `env/`, `conf/`) and read
  `deformable_env`: `FlexEnvWrapper`, `flex_env.step`, `rope_scene`, `conf/env/rope.yaml`.
- Probe-installed `newton==1.6.0` + `warp-lang==1.17.0` into `/tmp/newton_probe/.venv`
  (python 3.12). Confirmed Rod/add_rod, `newton.ik`, `SolverVBD`/`SolverMuJoCo`/
  `SolverCoupledProxy`, `download_asset("franka_emika_panda")`, `SensorTiledCamera`.
- Found the shipped near-exact template:
  `newton/examples/multiphysics/example_franka_cable_ik_pick_place.py`.
- Wrote `findings.md` (repo contract + DINO-WM reference + Newton API facts).
- Settled 3 design forks with the user (stick tool / metric units / two-view video).

### In flight
- Background: `python -m newton.examples franka_cable_ik_pick_place --viewer null
  --num-frames 40` — validates warp kernel compile on sm_120 (RTX 5090), asset
  download, and the MuJoCo+VBD coupled step. First run pays JIT + asset cost.

### Next
- Phase 2: scaffold `src/jepa_agent/envs/rope/`.

### Phase 2-5 done (same session)
- `pyproject.toml`: `envs-rope` extra (`newton[importers,sim]`, `warp-lang`,
  `gitpython` for the asset fetch, `imageio[ffmpeg]`), added to `all`; `uv lock` + sync.
- `src/jepa_agent/envs/rope/`:
  - `config.py` — pure constants + `RopeSceneConfig` (no newton/warp import, so the
    wrapper can validate knobs eagerly and `evaluate` stays simulator-free).
  - `state.py` — pure: state pack/unpack, Chamfer, `transform_state` (DINO-WM's
    `transfer_state` lifted to poses), `sample_push_action` (port of
    `sample_deform_actions`).
  - `scene.py` — `RopeScene`: Franka FR3 + welded capsule tool + VBD rod,
    MuJoCo/VBD proxy coupling, GPU IK, two headless raytraced cameras.
  - `wrapper.py` — `RopeAgentEnv(AgentEnv)`, lazy sim.
- Registered as `"rope"` in `envs/registration.py`.

### Measurements
- Scene builds; a push `[0.50,-0.20,0.50,0.15]` bends the rope (chamfer 0.264 m,
  rope stays on the table at z=0.008, all finite).
- CUDA graph capture: **35.8 s -> 3.1 s per push**, bitwise-identical result.
- `sample_push_action`: 500/500 sampled sweeps pass within 2 cm of the rope.

### Fixed along the way
- `download_asset` needs GitPython (ships in `newton[examples]`, not `[importers]`).
- Newton's default ground colour is near-black -> rope looked like it floated; set a
  light matte tabletop.
- Obs camera originally sat on the rope's own axis -> rope rendered as a single line.
- `reset` left the IK target at the origin, so the arm lunged off home on the next frame.
- MuJoCo line-search warning -> `ls_iterations` 20 -> 50.

### Phase 6-9 done — committed
- `docs/envs/rope.md`, CHANGELOG `[Unreleased]`, roadmap descoping note updated.
- `tests/envs/test_rope.py`: 23 pure (CI-safe, no Newton/GPU) + 4 `gpu`+`env` marked.
- Gates: ruff clean, `ruff format --check` clean, **mypy clean (132 files)**,
  full suite **436 passed / 19 skipped**, pre-commit all hooks pass, `uv lock --check` ok.
- Commit `8e468b4` on `hongyu/newton-rope`.

### Known limitations (documented in docs/envs/rope.md)
- Rollouts are NOT bitwise reproducible (~2-3 mm per push, 0.1-0.4 m after three):
  GPU contact nondeterminism amplified by chaotic deformable contact. State
  restore IS exact.
- Only the rope scene is ported; DINO-WM's granular and cloth FleX scenes are not.

### Deliverable
- `outputs/rope/rope_random_actions.mp4` (896x448, 60 fps, 1844 frames) — scene
  view beside the env's own 224x224 observation.
- `outputs/rope/rope_random_actions_obs.mp4` (224x224) — observation stream alone.

## Session 2 — 2026-09-13 — "how do we know where the goal is"

The question exposed a load-bearing bug.

### Answer
The goal is never drawn into the observation. It is a rope state reaching two
consumers separately: the env scores privileged `state_g` with Chamfer, and the
agent is shown a **goal image** that `planning.tasks.from_random_state` renders
via `env.reset(seed, state_g)` -> `ObsGoal`. The rollout video now renders that
same frame as a third labelled panel (SCENE | OBSERVATION | GOAL).

### Bug found by trying to render the goal
`solver.reset(state)` with default flags resets ALL state quantities, and BODY_Q
reset == "copy `model.body_q`" (the build pose), NOT "keep the authored pose".
So every reset silently discarded the restored rope:
- every episode started at the straight build rope;
- `sample_random_start_state` had no effect whatsoever;
- **the session-1 claim "restore is exact" was vacuously true** — the start WAS
  the build pose, so restoring to it trivially matched.
Fix: `solver.reset(state, flags=0)` + `CollisionPipeline.reset_contact_matching()`.

### Also fixed (same trace)
- Sampled starts inherited the build pose's disequilibrium: 1.4 cm lurch on the
  first simulated frame. Added `start_settle_frames=60`.
- `sample_push_action`'s degenerate fallback swept through the rope's raw
  centroid -> out-of-bounds actions once the rope was pushed out of reach.
- Workspace was barely wider than the rope, so pushes ratcheted it into a corner
  and stalled. Measured the FR3's real reach (x >= 0.32, radius <= ~0.80):
  widened to 0.40 x 0.68, shrank the rope to 0.26, added `ROPE_PLACEMENT_MARGIN`.

### Metric lesson
Drift must be measured in Chamfer over positions, never max-abs on the raw state:
round rod segments twist freely about their own axis, so a quaternion diff can be
near maximal while the rope has not moved. That misread looked like a 1 m explosion.

### Tests (33; each new one verified to fail without its fix)
starts differ from build pose and each other; restore a never-simulated state;
sample actions against a rope at and beyond the boundary; restore leaves no
residue (difference of two settles, not an absolute bound).

### Gates + commit
ruff / format / mypy clean, 439 passed 19 skipped, pre-commit, `uv lock --check`.
Commit `639d164`.

## Session 3 — 2026-09-13 — two rope models

Reference: `example_mujoco_franka_vbd_cable_admm_solver.py`. Verified byte-identical
between GitHub `main` and our pinned newton 1.6.0 — nothing in it is ahead of us.

### Adopted
- `rope_model`: `xpbd_chain` (default, ball-jointed rigid links, `SolverXPBD`) and
  `vbd_cable` (Cosserat rod, `SolverVBD`). Unknown names raise.
- `SolverCoupledADMM` replaces `SolverCoupledProxy`; `CollisionPipeline` unfiltered.
- Contact material from the reference (ke 6e4, kd 1.5e1, mu 0.9, margin 1e-3,
  gap 2e-3, rigid_gap 5e-3), substeps 16, MuJoCo 12 iters.
- State layout unchanged: both models are N capsule bodies -> `(N, 7)`. 12 segments.

### Retuned off the reference (it tunes for a carried 0.42 m payload)
- cable bend stiffness 0.08 -> 1e-3 (0.08 behaves like a rigid stick at our scale)
- chain capsules overlap (`chain_capsule_overlap`) — abutting capsules render as beads

### Measured
| | xpbd_chain | vbd_cable |
|---|---|---|
| per push (16 substeps) | 9.5 s | 11.6 s |
| per push (8 substeps) | 4.8 s | 5.9 s |
Restore exact under both; graph capture works under both; `flags=0` holds for XPBD.

### A correction worth remembering
Single-rollout straightness metrics are **noise-dominated** — individual values
span 0.18–0.91 regardless of setting. An early one-sample comparison said
`chain_joint_friction=1.0` beat 0.02; a 5-seed run says the opposite (median
end-to-end 0.30 vs 0.54; 3/5 rollouts folded vs 0/5). Kept the reference's 0.02.
Tune on medians across seeds or not at all.

### Also fixed
`test_start_state_is_a_resting_rope_in_the_workspace` asserted a rest height of
one rope radius; the true height is radius + CONTACT_GAP, and the old assertion
passed only because the gap exactly equalled its tolerance.

### Gates + commit
ruff / format / mypy clean, 442 passed 19 skipped, pre-commit, `uv lock --check`.
43 rope tests (29 pure + 14 GPU across both models). Commit `ff30692`.

## Session 4 — 2026-09-13 — chain DOF reduction

Question: "what is the current joint number, can we set fewer DOF?"

### Measured before
| model | rope joints | coords | DOF |
|---|---|---|---|
| xpbd_chain | 12 (1 FREE + 11 BALL) | 51 | 39 |
| vbd_cable | 11 ROD | 44 | 44 |

### Chosen (with the user): planar chain, 14 DOF, changed in place
1 D6 root (linear X,Y + angular Z) + 11 REVOLUTE about world +Z = 14 coords / 14 DOF.
Verified: joint types, DOF count, zero out-of-plane spread, restore exact, graph capture.

### Why it is better, not just cheaper
Revolute exposes `target_ke` (real bending stiffness) and `limit_lower/upper`
(bend-angle cap); BALL exposed neither. Fold-onto-itself is gone:
end-to-end median 0.913 (spread 0.878-0.915) vs ball chain 0.540 (0.412-0.913),
min segment spacing 100% of nominal, 0/5 folded.

### Two traps hit
1. **A planar root removes table friction.** Fixed height kinematically => no
   normal force => no Coulomb friction => the rope glides forever. Fixed with
   `chain_slide_friction` / `chain_slide_damping` on the root's linear axes
   (14 DOF means root translation + hinges cover the whole config space).
2. **`chain_bend_stiffness = 0.01` was reasoned, not measured, and wrong.**
   Straight-rope end-to-end reference = 0.9167. Measured: 0 -> 0.758,
   1e-4 -> 0.774, 3e-4 -> 0.798, **1e-3 -> 0.855 (default)**, 3e-3 -> 0.883,
   1e-2 -> ~0.91 AND one seed non-finite, 5e-2 -> 0.9167 (rigid stick).
   Useful range spans < 2 orders of magnitude. `step()` now raises on non-finite.

### Also
Both models build at `RopeScene.rest_height` = radius + CONTACT_GAP. The chain
previously sat inside the contact gap (links pushed 2 mm up against the joint);
out-of-plane spread is now exactly 0.

### Gates + commit
ruff / format / mypy clean, 442 passed 19 skipped, pre-commit, `uv lock --check`.
47 rope tests (29 pure + 18 GPU across both models). Commit `a1c0c9f`.

## Session 5 — 2026-09-13 — pivot: env step cost

Asked for an RL baseline under `agents/rl_agents/`; planned it, then the user
pivoted: **address the env cost first**. The plan (task_plan.md Part II) said
the same thing in its own way — at ~12 s/action no RL baseline finishes — so the
pivot is the plan's Phase 0 promoted to the whole task.

### Measured the cost (bench in `$CLAUDE_JOB_DIR/tmp/bench.py`)
Full table in findings.md. Headlines:
- one push = 10.42 s / 213 frames / 48.9 ms per frame
- **rendering is free** (0.65 ms per 224x224 frame) — the "disable rendering for
  RL" idea is dead, it was worth 0.006%
- **ADMM iterations are 94% of the frame cost** (5 -> 1 takes 47.4 -> 11.9 ms)
- MuJoCo knobs are worth exactly **0%** — the arm is free, only the rope costs
- **cost is flat in rope body count**: 12 / 24 / 48 / 96 segments all ~47 ms
  => the GPU is idle, this is kernel *dispatch* cost, not work

### Two independent multipliers, so two independent fixes
1. **Frame count.** `eef_speed=0.25` at 60 fps = 4.2 mm of tool travel per
   simulated frame, and ~83% of a push's frames have the tool nowhere near the
   rope. Implemented: a per-frame distance gate in `RopeScene.push` — step at
   `travel_speed` (new, 1.0 m/s) while the tool is more than `contact_gate`
   (new, 0.06 m) from the rope, at `eef_speed` inside it. The rope cloud is
   sampled once per push; it is exact until first contact and conservative after.
   `__post_init__` enforces gate > one fast step + contact distance.
2. **Solver budget.** ADMM/substeps/XPBD. Needs a fidelity study, running.

### Fidelity study (running)
5 seeds x 4 pushes, identical action sequences, each config scored by Chamfer
against a gold run (substeps 32, admm 8, old slow stepping). The env's own
`SUCCESS_CHAMFER_M` (2 cm) is the bar: diverging less than that from gold means
indistinguishable at the resolution the task is judged at. `shipped` vs `gold`
gives the noise floor to compare candidates against.

### Process notes (both cost a rerun)
- `s.replace()` is silent on no-match: a bench edit no-op'd and 7 variants died
  on KeyError. Switched the bench to `--overrides '<json>'`.
- Editing `scene.py` while a study ran meant later configs in the same shell
  script picked up the new default. Killed and relaunched with every speed knob
  stated explicitly in the overrides.
- Two GPUs: never run two jobs on one device, the timings contaminate
  (`seg48`/`seg96`/`fast` wall-clocks in ablation2.jsonl are unusable for this).

### The result that reframes the speed work

Scored against `shipped` (the env as it was), median Chamfer at push 1:

| config | divergence | note |
|---|---|---|
| `gold` = substeps 32, admm 8 | **0.0091 m** | 2.4x MORE solver work than shipped |
| `ts0.40` | 0.0142 m | 1.37x fewer frames |
| `ts0.50` | 0.0220 m | 1.58x fewer frames |
| `ts0.75` | 0.0358 m | 1.96x fewer frames |

**The shipped env sits ~1 cm from a far more converged reference**, and
`SUCCESS_CHAMFER_M` is 2 cm. So ~1 cm is this sim's inherent resolution, and the
bar for a cheap config is "no further from shipped than gold is", not "identical".

Method corrections made along the way (all cost a rerun, all recorded in
findings.md): reference must be `shipped` not `gold`; report divergence per push
index because rope pushing is chaotic; check that per-config start states and
sampled actions really are identical (they are — 26 um and 8.5 um); and add a
`shipped2` control, because XPBD/ADMM accumulate with atomics and the study
cannot resolve differences smaller than its own run-to-run noise.

### Still in flight
solver-only fidelity (substeps/admm/xpbd with travel_speed pinned), the
`shipped2` control, a pre-change run proving the distance gate is a no-op at
default settings, a settle-frames probe, and clean single-GPU re-timing.

### Shipped (commit 2547e64)
Default solver budget 16/5/16 -> 8/2/8. Clean isolated timings
(`CUDA_VISIBLE_DEVICES=0`, nothing else on the GPU):

| config | s/push | ms/frame | speedup |
|---|---|---|---|
| old default (16/5/16) | 10.26 | 48.17 | 1.00x |
| substeps 8 only | 5.33 | 25.02 | 1.92x |
| **8/2/8 (new default)** | **1.91** | 8.97 | **5.37x** |
| 8/1/8 | 1.21 | 5.68 | 8.48x |
| 8/2/8 + travel 0.40 | 1.41 | 9.22 | 7.28x |

`vbd_cable` at the new defaults: 2.78 s/push (was ~11.6).
GPU test tier: 24 passed on both rope models, suite now 56 s.
Gates: ruff / format / mypy / 444 passed 19 skipped / uv lock --check /
pre-commit all clean.

### Next lever, not started: batch the worlds
Cost is flat from 12 to 96 rope bodies, so the GPU is idle and this is kernel
dispatch. Newton 1.6 supports it directly: `ModelBuilder.replicate(builder,
world_count, spacing)` with first-class worlds, and `IKSolver(n_problems=N)` —
this scene already passes `n_problems=1`. `SensorTiledCamera` is built for tiled
multi-env rendering, and `envs/vector.py` already defines the `VectorAgentEnv`
ABC to land it behind. Work is mostly index bookkeeping in `_build_model`
(build one sub-builder, replicate, offset the body/joint/shape lists per world),
a batched `push` that runs every world to the max frame count and holds each
world's target once its own waypoints are done, and per-world reset/state.

### Second lever, not started: re-sync before contact
`tool_tip()` costs 0.058 ms, so the gate can read the ACTUAL tool rather than
the commanded target, and hold the target until tracking error collapses before
entering the gate. That removes the divergence mechanism instead of tuning under
it, and would unlock the 2.3x frame cut (and make cutting `settle_frames` safe).

## Session 5 (cont) — batched worlds + PPO, branch `hongyu/rope-rl-agent`

Commits: 5488a99 batching, 1854df9 PPO, 36b1344 render-script follow-up,
plus the evaluator.

### Batching: 28.1x at 64 worlds
Full table in findings.md. Frame cost 8.38 -> 12.24 ms going from 1 to 64
worlds, i.e. 1.46x the time for 64x the work; per-env push cost 1.890 -> 0.067 s.
Contact pairs exactly linear (309/world), so the unfiltered CollisionPipeline
that ADMM needs survives at scale — that was the one thing that could have
killed the idea. Worlds overlap in space and rely on Newton's collision groups,
so independence is asserted directly (0.7 mm, the sim's own noise).

### Mistakes made and caught
- Staged `src tests docs` and not `scripts/` in the batching commit, shipping a
  broken rollout renderer. Fixed in 36b1344, verified by *running* it.
- My first start-clearance projection moved the push 3.5 cm from the nearest
  segment — along the rope, landing beside its neighbour. The test caught it.
- Hypothesised that a fresh Gaussian policy would rarely touch the rope and
  need an action-space reparameterisation. Measured: ~46% of actions make
  contact. Wrong premise; no reparameterisation built.

### PPO status
Trains at ~8 push-steps/s across 32 worlds. Reward hovers -0.01..-0.10 with
success 0 through 3200 steps, which is uninformative this early. A random-action
control on identical seeds is running to give the floor.

### Still open
- Longer training run; 30k steps is likely an order of magnitude short.
- The workspace-escape measurement (per-rollout, tens of seeds).
- `sample_push_action`'s docstring claim about random sweeps rarely touching the
  rope is false at this scale (findings.md) — worth correcting in the source.

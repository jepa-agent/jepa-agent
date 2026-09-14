# Task Plan — Newton rope-manipulation env

## Goal

Add a rope-manipulation environment to `src/jepa_agent/envs/` built on the **Newton**
physics engine with a **Franka** arm, mimicking DINO-WM's PyFlex
`env/deformable_env` rope task, and deliver a rendered video of the robot
executing random actions in it.

Branch: `hongyu/newton-rope`, cut from `refactor/env`.

## Decisions (settled with the user, 2026-09-12)

| Fork | Decision |
|---|---|
| End effector | **Slender stick tool welded to the Franka flange** (capsule pusher, closer to PyFlex `pusher_len`) — not a grasp, not the bare hand |
| Units | **Metric, real Franka workspace** — rope ~0.40 m, push targets x∈[0.35,0.70] m, y∈[-0.25,0.25] m; 224×224 frames, 20 pushes/episode kept from DINO-WM |
| Video | **Two views**: the env's own 224×224 obs camera *and* a wide scene camera, both via the headless Warp raytracer (`SensorTiledCamera`) |

## Design (from findings.md)

- Rope = `newton.Rod.create_straight(...)` + `ModelBuilder.add_rod(...)`, solved by `SolverVBD`.
- Arm = `fr3_franka_hand.urdf` from `newton.utils.download_asset("franka_emika_panda")`,
  solved by `SolverMuJoCo` with PD position targets + gravity compensation.
- Arm↔rope contact = `newton.solvers.experimental.coupled.SolverCoupledProxy`,
  exposing the hand/stick bodies to VBD as proxies.
- EEF control = `newton.ik.IKSolver` (position + rotation + joint-limit objectives).
- Action = DINO-WM's 4-D planar push primitive `[x_start, y_start, x_end, y_end]`,
  expanded into 4 TCP waypoints and tracked by IK, one wrapper `step` per primitive.
- State = rope node positions `(n_nodes, 3)` flattened; `evaluate` = Chamfer distance
  to a goal point cloud (pure numpy, no simulator), mirroring `FlexEnvWrapper.eval_state`.
- Goal sampling = rotate the start rope cloud about the up axis by `U(0,90)°` and
  translate, as upstream does.

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | Recon: clone DINO-WM ref, probe Newton API, pick branch | complete |
| 1 | De-risk: run Newton's Franka+cable example headless on this box | complete |
| 2 | Scene module: `rope/scene.py` — table, Franka + stick tool, rod, solvers | complete |
| 3 | Control: IK waypoint tracking for the 4-D push primitive | complete |
| 4 | Rendering: `SensorTiledCamera` obs camera + scene camera | complete |
| 5 | `RopeAgentEnv` wrapper: AgentEnv surface, state/goal/Chamfer evaluate | complete |
| 6 | Repo integration: registration, `envs-rope` extra + `uv lock`, docs, CHANGELOG | complete |
| 7 | Tests: unit (pure `evaluate`) + `gpu`/`slow`-marked sim smoke test | complete |
| 8 | **Deliverable**: random-action rollout script → mp4 (both views) | complete |
| 9 | Quality gates: ruff, mypy, pytest, pre-commit; commit on branch | complete |
| 10 | Goal visibility + the restore bug it exposed (session 2) | complete |
| 11 | Two rope models: XPBD chain (default) + VBD cable, ADMM coupling | complete |
| 12 | Chain DOF reduction: planar root + hinges, 39 -> 14 DOF (session 4) | complete |

## Constraints from CLAUDE.md

- Absolute imports from `jepa_agent`; must work from an installed wheel (no repo-root paths).
- New dependency ⇒ own extra in `pyproject.toml`, then `uv lock`.
- `CHANGELOG.md` under `[Unreleased]`.
- Merge commits only; never rebase/squash/force-push.
- No files >500 KB committed — **the mp4 and any downloaded Franka asset must
  stay out of git** (write to an ignored output dir, hand the path to the user).
- Per-env success criterion documented under `docs/envs/` and pinned by a test.

## Errors Encountered

| Error | Attempt | Resolution |
|---|---|---|
| `newton-physics` PyPI package is a dead stub | 1 | Renamed upstream; use `newton` (1.6.0) |


## Phase 11 — two rope models (session 3)

Reference: Newton `examples/multiphysics/example_mujoco_franka_vbd_cable_admm_solver.py`
(verified byte-identical between GitHub `main` and our pinned newton 1.6.0, so
nothing in it is ahead of the version we depend on).

What that example teaches, and we adopt:

- **XPBD rigid chain as the default payload**, VBD cable kept as an A/B alternate
  (`--payload-kind {xpbd-chain, vbd-cable}`, default `xpbd-chain`).
- Chain construction: one capsule link per segment (capsule rotated 90 deg about
  +Y so its +Z axis lies along the chain), `add_joint_free` for the root and
  `add_joint_ball(friction=0.02, collision_filter_parent=True)` between links,
  all wrapped in one `add_articulation`.
- **`SolverCoupledADMM` instead of `SolverCoupledProxy`**: robot/payload contact
  comes from the model's own collision pairs via a `ContactPair(source, destination)`
  rather than exposing gripper bodies to the deformable solver as proxies. One
  coupling path serves both payload kinds.
- Plain `CollisionPipeline(model)` (unfiltered), since ADMM needs the robot-payload
  pairs the current ground-only filter deliberately excludes.
- Stiffer, better-tuned contact material than we ship: `ke` 5e4-6e4, `kd` 1e1-1.5e1,
  `mu` 0.9, `margin` 0.001, `gap` 0.002, `rigid_gap` 0.005.

Design notes:

- **The state layout is unchanged.** Both models are N capsule bodies with 7-DOF
  poses, so `(N, 7)` still describes them and `state.py` (Chamfer, goals, action
  sampling) needs no edit. Restore stays `body_q` assignment + `eval_ik`.
- Segment count must respect capsule proportions: the chain needs
  `segment_length > 2 * radius` for a non-degenerate capsule. At rope_length 0.26
  and radius 0.008 that caps us near 12 segments (the reference runs 0.42 m / 11
  segments / radius 0.012, i.e. segment_length ~3.2x radius).

Steps:

1. Config: `rope_model` knob + per-model parameter blocks + ADMM parameters.
2. Scene: `_emit_xpbd_chain` / `_emit_vbd_cable`, payload solver factory, ADMM coupling.
3. Verify per model: builds, push deforms the rope, restore exact, stable, graph capture.
4. A/B: same seed and actions through both models; compare and render.
5. Tests parametrized over both models; docs; CHANGELOG; commit.

Open risks to check, not assume:
- Does `solver.reset(state, flags=0)` keep restore bit-exact under XPBD as it does
  under VBD?
- Does CUDA graph capture work with `SolverCoupledADMM`?
- Does an unfiltered `CollisionPipeline` change the ground-contact behaviour we tuned?

---

# Task Plan — Part II: RL baseline for the rope env  (PROPOSED, awaiting approval)

## Goal

`src/jepa_agent/agents/rl_agents/` — a model-free RL baseline that learns the
rope goal-reaching task the planner is evaluated on, scored by the *same*
criterion (`RopeAgentEnv.evaluate`, Chamfer < 2 cm), so "world model + MPC" has
a number to beat.

## The one fact that shapes everything: the env costs ~12 s per action

`docs/envs/rope.md`: ~11.8 s per push at 16 substeps, ~6 s at 8 (a push is
several hundred sim frames of IK tracking + MuJoCo + XPBD). 20 pushes/episode.
Single-env, serial: **50k env steps = 3.5 days**. So the baseline is a
throughput problem before it is an algorithm problem. Consequences:

- **State-based, not pixel-based.** The policy sees the privileged rope cloud
  (12x3), not the 224x224 frame. Pixel RL needs ~10x the samples; it is not
  reachable at this env cost. This makes the baseline an *oracle-state* upper
  bound, which is the honest way to caption it.
- **Off-policy + HER.** SAC with hindsight relabelling: goals are rope states,
  and every failed rollout is a successful rollout for the state it reached, so
  relabelling costs zero env steps. This is the single biggest sample-efficiency
  lever available for free.
- **Parallel envs.** N worker processes on the one GPU (SB3 `SubprocVecEnv`).
  Newton kernels here are small and launch-latency-bound, so processes should
  scale several-fold. Phase 0 measures it instead of assuming.
- **8 substeps, no rendering during training** (both measured in Phase 0 first).

## Decisions to settle with the user

| # | Fork | Options | Recommendation |
|---|---|---|---|
| A | Algorithm impl | `stable-baselines3` SAC + `HerReplayBuffer` (new extra) vs. ~250 LOC in-repo SAC | **SB3** — do not reimplement SAC's entropy tuning/target updates; risk is dep resolution against the existing gymnasium/mani_skill pins (fallback: pin, or hand-roll) |
| B | What the policy sees | privileged rope state (oracle) vs. 224x224 obs | **state** — pixels are out of budget at 12 s/step |
| C | Where it is evaluated | its own gym rollout loop vs. `run_episode` as a `BaseAgent` | **own loop, same metric.** `EpisodeView` exposes only frames and verdicts by design; a state-based policy cannot enter it without breaching that seam. A `PolicyAgent(BaseAgent)` is deferrable (it only becomes buildable if/when we train from pixels) |
| D | Scope of throughput work | N processes (0 env changes) vs. in-sim vectorization (replicate the scene N x in one Newton model) | **processes now**, in-sim vectorization flagged as the follow-up if 50k steps proves not to be enough |

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | **Measure** the budget: per-push cost at 16/8 substeps, render's share of it, throughput vs. K parallel processes. Numbers -> `findings.md`; they pick `n_envs`, `substeps`, and whether rendering can simply stay on | proposed |
| 1 | `rl` extra in `pyproject.toml` + `uv lock`; verify it resolves against the current pins | proposed |
| 2 | `rl_agents/goal_env.py` — `RopeGoalEnv(gymnasium.Env)`: Dict obs (`observation`/`achieved_goal`/`desired_goal`), Box action in metres over the workspace, batched-Chamfer `compute_reward` (HER calls it on relabelled batches), success from `SUCCESS_CHAMFER_M`, 20-push truncation, seeded start/goal from the env's own samplers | proposed |
| 3 | `rl_agents/train.py` — SAC + HER over `SubprocVecEnv`, eval callback on held-out seeds, checkpoints, config-driven W&B; thin `scripts/train_rope_sac.py` entry in the repo's argparse style | proposed |
| 4 | `rl_agents/rollout.py` + reuse of `scripts/render_rope_rollout.py` — evaluate a checkpoint: success rate, final Chamfer, video | proposed |
| 5 | Tests: unit (spaces, batched == pairwise Chamfer, truncation, seed determinism — all sim-free) + `gpu`-marked smoke (200 train steps) | proposed |
| 6 | `docs/agents/rl-baseline.md`, CHANGELOG `[Unreleased]`, ruff/mypy/pytest/pre-commit, commit on branch | proposed |
| 7 | **Training run** — overnight, report the learning curve against the planner's number | proposed |

## Constraints (inherited)

Absolute imports; new dep -> own extra + `uv lock`; CHANGELOG; merge commits
only; no checkpoints/videos in git (ignored output dir, path handed over);
W&B project from config, never hardcoded.

---

# Task Plan — Part III: env step cost  (ACTIVE — supersedes Part II)

## Goal

Make one rope-env action cost far less than 10.4 s. Part II's premise was that
an RL baseline is a throughput problem before it is an algorithm problem; this
is that problem, taken first.

## What the measurements settled (findings.md has the tables)

- Rendering is **free** (0.65 ms/frame). Closed.
- The arm is **free** — MuJoCo knobs move nothing. Only the rope costs.
- **ADMM iterations are ~94% of the frame**; XPBD matters only because it runs
  inside ADMM (80 XPBD iterations per substep).
- Cost is **flat in rope body count** (12/24/48/96 segments all ~47 ms/frame):
  the GPU is idle, this is kernel dispatch, not work.
- **83% of a push's frames** have the tool nowhere near the rope.

## Phases

| # | Phase | Status |
|---|---|---|
| A | Profile the push: per-frame, per-knob, per-phase | complete |
| B | **Frame count** — distance-gated tool speed in `RopeScene.push` (`travel_speed`, `contact_gate`) | code done; **224 -> 98 frames/push (2.29x)** measured over 200 sampled pushes; fidelity pending |
| C | **Solver budget** — fidelity study vs a gold run (substeps 32 / admm 8), 5 seeds x 4 pushes, identical actions. Accept a config only if its Chamfer divergence from gold stays under the env's own 2 cm success threshold | running |
| D | Re-time B+C cleanly on an idle GPU; update `docs/envs/rope.md` cost table | pending |
| E | Tests for the gate (frame count drops, contact frames still at `eef_speed`, config validation) + gates + CHANGELOG + commit | pending |
| F | **Batched envs** — replicate the scene N x in one Newton model (`add_builder`, `IKSolver(n_problems=N)`, tiled camera, `VectorAgentEnv`). The flat body-count scaling says this is close to free per env. Needs approval: it is a real change to `scene.py`, not a knob | proposed |

## Acceptance bar for any speed change

Chamfer divergence from the gold run, after 4 pushes, median and max over 5
seeds, against the `shipped`-vs-`gold` noise floor. Under `SUCCESS_CHAMFER_M`
(2 cm) = indistinguishable at the resolution the task is scored at. Single-seed
comparisons are noise-dominated here (session 3's lesson) and are not evidence.

## Decision (2026-09-13, from the measurements in findings.md)

| | choice | why |
|---|---|---|
| Solver budget | **`substeps=8`, `admm_iterations=2`, `xpbd_iterations=8`** | 5.5x, push-1 divergence 16 mm against a sim whose own resolution is ~9 mm (gold) and whose success threshold is 20 mm |
| `admm_iterations=1` | documented, not default | 8.4x at 18 mm — the data says it costs nothing extra, but a single ADMM pass leaves no convergence margin for contact states 20 pushes never visited |
| `travel_speed` | **stays 0.25 (off)** | only 1.34x, and its failure is *stochastic* — the same config diverged on 2 of 3 identical runs at 1.0 m/s. A speed tuned just under a cliff is not a fix |
| `settle_frames` | unchanged, documented | measured worth ~1 mm for 9% of a push, but cutting it is only safe while the lift stays slow — leave the knob alone rather than couple two changes |
| Batching | **next, and the real lever** | cost flat 12 -> 96 rope bodies; `ModelBuilder.replicate(world_count=N)` and `IKSolver(n_problems=N)` are the supported idiom and this scene already passes `n_problems=1` |

Caveat to carry forward: 5 seeds x 4 pushes sizes the speed/fidelity trade but
does **not** certify the dynamics distribution. Re-check on many more seeds
before collecting a dataset at the cheaper budget.

---

# Task Plan — Part IV: batched worlds + PPO  (ACTIVE, branch `hongyu/rope-rl-agent`)

## Goal

N rope worlds in one Newton model, then a PPO baseline on top. Justified by the
measurement in Part III: frame cost is **flat in rope bodies** (12/24/48/96, and
downward 4/6/8/12 — cutting DOF saves 0.1%), so the GPU is idle and the cost is
kernel dispatch. Batching puts N worlds in the same kernels.

PPO rather than an off-policy method is the right pairing *given* batching: it is
sample-hungry but parallelizes almost perfectly across envs.

## The template

`newton/examples/multiphysics/example_franka_cable_ik_pick_place.py` — the example
this scene was derived from — is **already multi-world**. Confirmed idioms:

- single-world `template` builder (arm + tool + rope, no ground) ->
  `builder.replicate(template, world_count=N)` -> ground plane added ONCE to the
  main builder -> `color()` -> `finalize()`;
- index lists expand as `world * per_world_stride + id`;
- `joint_q.reshape((N, -1))[:, :n_coords]` is the arm — arm coords come first in
  each world;
- **one** Franka-only IK model with `IKSolver(n_problems=N)`;
- MuJoCo budgets scale: `njmax=max(256, 64N)`, `nconmax=max(64, 16N)`.

## The risk to measure first

Our `CollisionPipeline` is **unfiltered** on purpose — `SolverCoupledADMM` reads
the robot-rope pairs out of it, so it cannot be filtered to ground pairs the way
the example's proxy coupling allows. If broad-phase pairs grow quadratically in N
the whole idea dies. Newton assigns each replica its own world, so pair
generation *should* stay within-world and linear; that is an assumption, and it
is phase B's job to kill or confirm it.

## Phases

| # | Phase | Status |
|---|---|---|
| A | Refactor `_build_model` into `_emit_world` + replicate, `world_count=1` default | **complete** — 24 GPU tests still pass at N=1 |
| B | **Measure frame cost vs N**. Go/no-go | **complete** — 28.1x at N=64; contact pairs exactly linear, so the unfiltered pipeline survives |
| C | Batched `push` / `reset` / `rope_state` / `tool_tip` | **complete** |
| D | Tiled rendering for N worlds | **complete** — the camera was already world-aware; output is `(N, h, w, 3)` |
| E | `RopeVectorAgentEnv(VectorAgentEnv)` | **complete** — commit 5488a99 |
| F | `agents/rl_agents/`: task + PPO + train entry | **complete** — no new dependency |
| G | Tests, docs, CHANGELOG, gates, commit | in progress |

### Decisions taken in F

- **PPO written out, not pulled in.** The env is batched *inside the simulator*,
  so `RopeGoalTask` already exposes the synchronous `(num_envs, ...)` interface
  PPO wants; stable-baselines3 would need a gymnasium shim costing about as much
  code as the algorithm, plus a dependency and a lock entry. PPO has no replay
  buffer, target network or entropy auto-tuning to get subtly wrong.
- **Fixed-horizon synchronous episodes.** Per-env auto-reset would mean restoring
  a subset of worlds, but `RopeScene.reset` re-homes every arm and clears solver
  history for the whole model — a partial reset would perturb the envs meant to
  keep running. Fixed horizons cost PPO nothing.
- **Potential-based reward** (Chamfer closed per push, in rope-lengths) plus a
  one-off success bonus: bounded return, unchanged optimal policy, and it
  telescopes — which is asserted as a test.
- **The workspace-escape worry does not apply to the policy.** The degenerate
  fallback lives in `sample_push_action`, which a policy never calls; it emits 4
  numbers in the box. The rope being pushed out of reach is a difficulty for the
  agent, not a broken mechanism.

## Open question that must be settled before F

Random rollouts push the rope out of reach: **20-35% of pushes degenerate** into
the full-x-range fallback action, under both old and new solver defaults, and
40-60% of 8-push rollouts end with the rope partly outside the workspace. A
20-push PPO episode would spend much of its time in states with no valid action.
Needs a per-rollout measurement across tens of seeds, then an episode-design
decision (horizon, termination when the rope leaves the box, or wider workspace).

# TBD: reference-parity decisions to revisit

Findings from review that are deliberately **not** fixed: in each case the
reference implementation (released adajepa / dino_wm) behaves the same way,
the datasets or reported numbers embed that behavior, and a unilateral "fix"
would silently diverge from what we are reproducing. Each needs a deliberate
decision — typically bundled with a dataset regeneration or a major-version
break — rather than a drive-by patch. Code comments at the affected sites
point here.

## 1. `add_plus` moment of inertia (`envs/pusht/env.py`)

The "+" block's inertia sums three copies of the horizontal bar's moment
(`vertices1` passed to all three `moment_for_poly` calls) instead of
bar + top arm + bottom arm. The dropped parallel-axis terms make the coded
inertia ~21% low, so the block rotates ~27% more per unit contact torque than
its geometry implies. Collision shapes and mass are correct.

Why preserved: the released adajepa env has the identical lines
(`pusht_env.py:885-886` there), so the pushobj datasets — "+" is a training
shape — and the paper's "+" results embed these dynamics, and the trained
world models learned them. Correcting the env alone would make executed
dynamics disagree with both, a self-inflicted dynamics shift. Same category
as the preserved diffusion-policy `add_tee` inertia quirk. (Note the whole
shape family also gives each piece the full body mass when computing moments,
so even the "corrected" sum would not be textbook-exact.)

Revisit when: the pushobj datasets are regenerated — fix the inertia and the
data together, then retrain.

## 2. Planners do not clamp actions (`planning/planners/gd.py`, `cem.py`)

GD and CEM optimize action sequences without clamping to the env's bounds, so
imagined rollouts can use actions the env would saturate.

Why preserved: neither the released adajepa planners nor the dino_wm planners
clamp; adding one changes planning behavior and success rates away from the
reference. Verified against both reference codebases.

Revisit when: benchmarking beyond reproduction — clamping (or a squashing
parameterization) is likely a strict improvement once parity no longer
matters, but it must land as an explicit, config-gated protocol change.

## 3. Evaluator diagnostic distances are elementwise, not L2
(`planning/evaluator.py`)

`mean_visual_dist` / `mean_proprio_dist` take `np.linalg.norm(..., axis=1)`
over a singleton frame axis, so despite the name they are mean absolute
differences, not per-sample L2 norms.

Why preserved: the dino_wm evaluator computes them identically, and these
metrics exist to compare old-stack vs new-stack runs — a comparison that only
works if both sides compute the same quantity. Success rates are unaffected
(they come from `env.eval_state`).

Revisit when: the old-vs-new comparison is retired; then rename or fix the
metric (`mean_visual_absdiff`, or a real per-sample L2) in one deliberate
change.

## 4. Two-room env: keep it at all? (`envs/tworoom/`)

The two-room ("wall") env is a heavily simplified task — a point agent, one
wall, one door, torch-rendered frames. It is in the port because the paper
reports on it, but whether it belongs in the released suite is an open
question. Known limitation while it stays: `update_env` applies a per-sample
layout only when **both** `fix_wall_location` and `fix_door_location` are
present — a partial update raises `KeyError` instead of moving just the
wall or just the door (review finding; left as-is pending the inclusion
decision).

Revisit when: the released env suite is decided.

## 5. No rewards on `Feedback` (`envs/core.py`)

`Feedback` carries frames, success verdicts, the executed actions, and the
rows they cover — not rewards. Every sim here computes a reward internally
(`step_multiple` returns it) but `BaseEnvWrapper.step` strips it, and the
vector envs / corruption wrapper never see it.

Why: the JEPA world models are reward-free — planning optimizes latent
distance to a goal, adaptation minimizes prediction error — so a reward slot
would be dead weight on the agent seam (and, unplumbed, a false promise; a
review caught exactly that).

Revisit when: a task or model that consumes rewards lands (an RL baseline, a
reward-shaped objective). Then add `reward: (rows, T)` to `Feedback`, forward
it in `BaseEnvWrapper.step`, stack it in `_stack_feedback`, pass it through
`CorruptionWrapper.step`, and restrict it to the live rows in
`BatchEpisode.step` — one change, all layers.

## 6. Planning task/segment files are pickles (`planning/tasks.py`)

`PlanTargets.load` and the segments goal source `pickle.load` their inputs;
pickle executes arbitrary code on load.

Why preserved: format compatibility with the files the reference stack and
existing experiments produce; today all files are self-produced.

Revisit when: before distributing such files or accepting third-party ones —
migrate to `npz`/safetensors (this one is a hard requirement for the public
release, not a preference).

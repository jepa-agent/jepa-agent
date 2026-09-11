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

# Design axes deferred from the world-model refactor

Raised in the review of the world-model refactor (PR #25) and deliberately
left out of it. Each is compatible with the contracts in
[design/world-model.md](design/world-model.md) as they stand and lands as an
additive change when needed; none blocks current training or planning.

## 7. Predictor carried state (`models/base.py`, `Predictor`)

`Predictor.forward(z, a)` is the teacher-forced window: stateless, recomputed
each call, ideal for parallel training. `JEPAWorldModel.rollout` re-feeds the
last `num_hist` frames at every step. Two future needs push past that:
long-horizon dependence beyond the window, and streaming rollout that does
not recompute the window per step (a KV cache or a recurrent/SSM state).

What the current design supports: an optional carried state on the predictor,
without touching the training contract:

```python
class Predictor(nn.Module, ABC):
    def forward(self, z, a) -> Tensor                        # teacher-forced window, unchanged
    def init_state(self, z_hist, a_hist) -> State            # default: the window itself
    def step(self, z_t, a_t, state) -> tuple[Tensor, State]  # default: append, trim to num_hist, forward
```

Every existing predictor keeps identical numerics through the defaults; a
memory predictor overrides `step`. `rollout` switches to `step` and still
returns one tensor, so the planners, the evaluator, and the open-loop eval,
which only call `rollout`, are untouched. `num_hist` stays the predictor's own
policy, so a memory predictor may read it as "context to compress"; the
dataset slicer sizes training windows from it, so longer context is asked for
through it. A separate `Memory` component is the heavier alternative.

Revisit when: a predictor needs memory beyond the window, or rollout cost at
inference matters.

## 8. Historical context: raw stack or compressed (predictor internals)

Whether the past is a raw frame stack or a learned, compressed context is a
predictor implementation detail today: the encoder emits per-frame tokens and
the predictor decides what it keeps. Named here as a design axis because a
compressed context scales to longer horizons and is cheaper than a growing
window. No contract change; item 7 is where it would surface.

Revisit when: item 7 is built.

## 9. Intermediate logging through trainer-attached hooks (`training/trainer.py`)

The `Objective` composes: named terms, weights, the head/source/detach wiring,
summed for backprop. Its per-term scalars are a byproduct and the ceiling of
what it can see. Intermediate statistics (per-layer token variance, attention
maps, gradient norms) need forward-pass internals, so they belong to forward
hooks the trainer attaches to `encoder`, `predictor`, and `heads.<name>`,
whose attribute names are already a stable contract. Component `forward`s
stay pure; the trainer stays the one logging aggregator, merging the
objective's terms, hook-captured probes, and cadence-gated artifacts.

What the current design supports: a `training.probes` list naming hook
targets by attribute path. Two details for when it is built: attach hooks to
the unwrapped model (DDP calls the inner module, so they fire under it), and
gather probe values across ranks the way the term logs are gathered.

Revisit when: the first intermediate statistic is wanted on a dashboard.

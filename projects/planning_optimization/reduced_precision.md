# Reduced precision (autocast)

With `planner.precision=bf16`, planning rollouts run the world model's
arithmetic under bf16 autocast. It roughly halves planning time on the patch
encoder, but it is **not a free win**, because success drops in three of four
cells and peak memory rises.

## Usage

Set `planner.precision=bf16` to turn it on for the CEM or GD planner. The
default is `fp32`, and training is untouched. The setting works on CUDA only,
and on another device the planner logs a warning and runs in fp32. The other
reduced-precision mode is [Reduced precision (full cast)](full_cast_precision.md).

```python
# CEMPlanner.plan in jepa_agent/planning/planners/cem.py, scoring one episode's candidates
with torch.no_grad(), self._amp():  # bf16 autocast when precision="bf16" on CUDA, else a no-op
    i_z_obses = self.wm.encoder.split(
        self.wm.rollout_from_z(z=cur_z_obs_0, act=self._cast_in(action), predictor=self.predictor)
    )
# outside autocast: the objective and the ranking run on latents cast back to fp32
loss = self.objective_fn(self._fp32(i_z_obses), cur_z_obs_g, step=step)
topk_idx = torch.argsort(loss)[: self.topk]
# GDPlanner.plan wraps its rollout in self._amp() the same way
```

| | |
|---|---|
| **Turn it on when** | planning throughput is the bottleneck: sweeps, large evaluation batteries, many candidates per plan, anything where halving planning time changes what is feasible |
| **Leave it off when** | the run is a reported result, a baseline others will compare against, or anything where a point or two of success rate matters |
| **You gain** | 54–55% less planning time in every cell; 12.5 s off each episode-replan in closed loop + CEM |
| **You pay** | success down in 3 of 4 cells (up to −0.033); peak memory **up** 4–10%; tensor-level numerical agreement ~28,000x looser |
| **Setup cost** | none: one config flag, no build step, no first-call penalty |

## Parity

Success moves down in three of four patch-encoder cells, with three-seed
deltas of −0.007, −0.033, +0.000 and −0.020. Each is under its cell's
[reference value](measurement_protocol.md#success-differences), but **three of
four are negative and none is positive**. This is the only one of the four
changes with that pattern. A single-seed screen at seed 100 was worse still,
at 0.00, −0.08, −0.02 and −0.08.

The quality cost depends on the planner. In closed loop with CEM, mean final
`state_dist` improves from 78.68 to 75.54 while success dips by 0.007. GD is
the worse case on every signal, with the largest success drop, a worse
distance and a worse final planning loss. The drop is the direction reduced
precision is expected to produce, and
[Planner sensitivity to the cast](full_cast_precision.md#planner-sensitivity-to-the-cast)
explains why the gradient planner pays and the search planner does not.

Numerical agreement degrades sharply. The tensor-level attention comparison
gives about 1.2e-07 at full precision and **about 3.4e-03 under bf16**, roughly
28,000x larger. The planner casts latents back to fp32 for the objective, so
the reduction and the ranking are not computed in bf16. The latents arrive
already rounded, though, and the cast cannot recover what they lost.

Running this change's commit at `planner.precision=fp32` reproduces `main` in
closed loop, so the deltas come from the flag and not from other code.

| | CEM | GD |
|---|---|---|
| success | 0.920 vs 0.920 | 0.733 vs 0.733 |
| s / episode-replan | 23.29 vs 23.30 | 2.88 vs 2.88 |
| peak memory | 13.2 vs 13.2 GB | 44.1 vs 44.1 GB |

## Patch-encoder results

These cells use the PushT workload and the `main` baseline of the
[measurement protocol](measurement_protocol.md#patch-encoder-setup).

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.913 (−0.007) | 0.92/0.96/0.88 → 0.92/0.96/0.86 | 23.29 → 10.77 (**−53.8%**) | 13.2 → 13.7 GB (**+4.0%**) |
| closed loop, GD | 0.733 → 0.700 (**−0.033**) | 0.78/0.70/0.72 → 0.70/0.68/0.72 | 2.88 → 1.30 (**−54.8%**) | 44.1 → 48.4 GB (**+9.8%**) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → 0.66/0.68/0.76 | 23.30 → 10.79 (**−53.7%**) | 13.2 → 13.7 GB (+4.0%) |
| open loop, GD | 0.533 → 0.513 (−0.020) | 0.58/0.48/0.54 → 0.50/0.52/0.52 | 2.85 → 1.28 (**−55.0%**) | 44.1 → 48.4 GB (+9.8%) |

Closed loop with CEM has the largest absolute saving of any cell, 12.5 s off
each episode-replan. For scale, the baseline's own spread across seeds is
0.88–0.96 in that cell, wider than any delta in the table.

![reduced precision, patch encoder](assets/patch_bf16.png)

*Seconds per episode-replan (log scale), peak memory and mean success rate,
`main` against reduced precision, with seeds as dots.*

### Other logged metrics

Values are three-seed means, and lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → **75.54** | 44.99 → 21.02 | 0.084 → 0.074 | 13.79 → 14.04 GB |
| closed loop, GD | 50.86 → 52.86 | 0.707 → 0.336 | 1.218 → **1.372** | 46.57 → 50.62 GB |
| open loop, CEM | 42.71 → 42.69 | 116.5 → 54.0 | 0.170 → 0.171 | 13.79 → 14.04 GB |
| open loop, GD | 47.10 → 50.02 | 1.423 → 0.640 | 13.053 → 13.935 | 46.57 → 50.62 GB |

Closed loop with CEM improves on both distance and final loss. Open loop with
CEM splits, slightly better on distance and slightly worse on loss. Both GD
cells worsen on both. Reserved memory rises too, so the memory increase is not
only allocator fragmentation.

### Timing spread across seeds

| Cell | off, per seed | on, per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 10.766/10.774/10.764 | 0.1% / 0.0% | −53.8% |
| closed loop, GD | 2.882/2.874/2.870 | 1.296/1.298/1.301 | 0.2% / 0.2% | −54.8% |
| open loop, CEM | 23.313/23.295/23.292 | 10.794/10.787/10.796 | 0.0% / 0.0% | −53.7% |
| open loop, GD | 2.835/2.853/2.849 | 1.275/1.294/1.269 | 0.3% / 1.0% | −55.0% |

The time saving is not in doubt. It is about 54%, against a largest re-run
difference of 0.089% ([Repeatability](measurement_protocol.md#repeatability))
and a cross-seed spread of at most 1.0%. The uncertainty in this change is all
on the success side.

## Pooled-encoder results

The baseline here is the unchanged pooled arm at the same commit, and the arm
adds `planner.precision=bf16`
([Pooled encoder](measurement_protocol.md#pooled-encoder)).

![reduced precision against baseline](assets/pooled_bf16.png)

*Seconds per episode planned (log scale), peak memory and mean success rate,
baseline against reduced precision, with seeds as dots.*

| cell | s/episode off → on | speed | peak GB off → on | success off → on | goal dist |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → **0.3474** | **3.76x** | 1.070 → 0.828 | 0.520 → 0.587 | −3.6 |
| open loop, CEM | 1.3387 → **0.3734** | **3.58x** | 1.070 → 0.828 | 0.193 → 0.167 | −0.9 |
| closed loop, GD | 0.1664 → 0.1820 | **0.91x** | 0.509 → **0.570** | 0.567 → 0.540 | **+19.4** |
| open loop, GD | 0.1282 → 0.1500 | 0.85x, marginal | 0.509 → **0.570** | 0.207 → 0.187 | +2.4 |

The result splits by planner. CEM gains 3–4x. GD is slower and its memory
rises, the same direction the patch measurements saw. On the pooled encoder,
then, the guidance for GD points the other way from the patch results.

This change has the largest quality movement in the pooled grid. Goal distance
rises by 19.4 in closed loop with GD, and success is lower in 3 of 4 cells. In
the instrumented pass, it is also the only change whose objective differs from
the baseline in every cell. It is the only change that alters numeric
precision by construction, which fits that observation, though one seed cannot
tie the two together.

The single-seed
[instrumented pass](measurement_protocol.md#timed-grid-and-instrumented-pass)
agrees in direction.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 3.76x | 3.97x |
| closed loop, GD | 0.91x | 0.78x |
| open loop, CEM | 3.58x | 3.63x |
| open loop, GD | 0.85x | 0.94x |

## Caveats

- **Peak memory rises**, by 4.0% with CEM (+0.5 GB) and 9.8% with GD
  (+4.3 GB). The cause is not traced. bf16 copies held alongside their fp32
  sources are one plausible explanation, but the two increases differ by more
  than a common cast cache would suggest. This setting gives no memory saving.
- Host placement may confound two pooled cells. Open loop with CEM met the
  64-CPU host on 3 of 3 runs, against 0 for the baseline, and the direction and
  size of that effect were not established. Open loop with GD carries the
  reverse asymmetry, 2 runs against 1, so do not quote its magnitude.
- The result comes from one checkpoint, one env and one card, and is untested
  at other scales.

## Reproduction

The patch-encoder tables compare `main` against
[`dd029b8`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/dd029b8015868fa3451581310efbda1a34d33d7c),
*Planner acceleration PR1/4: bf16 autocast, isolated*. Later code adds the
`bf16-full` mode. Run the
[re-run commands](measurement_protocol.md#re-run-commands) at both commits, and
add `planner.precision=bf16` for the reduced-precision arm.

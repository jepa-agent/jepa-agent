# Encode the start once

Each replan encodes the episode's starting observation once and reuses the
latent for every candidate. `main` copies the pixels for each candidate and
encodes every copy, although the candidates are identical at that point. The
plots and tables call this arm the latent-entry rollout.

Planning is faster in every cell, and success is identical to `main` at every
seed. Peak memory rises by 16 MB, and closed-loop output is not bit-exact.

## Usage

Encode-once is always on in the CEM and GD planners and has no flag.

```text
# sketch of CEMPlanner.plan in jepa_agent/planning/planners/cem.py
# main: every candidate batch re-encodes the same start frame
for i in range(opt_steps):
    for traj in range(n_evals):
        cur_trans_obs_0 = repeat(trans_obs_0[traj], num_samples)   # pixels
        i_z_obses = wm.rollout(obs_0=cur_trans_obs_0, act=action)  # encodes every copy

# this change: one encode per plan, and the latent is repeated
z_obs_0 = wm.encode(trans_obs_0)
for i in range(opt_steps):
    for traj in range(n_evals):
        cur_z_obs_0 = repeat(z_obs_0[traj], num_samples)           # latents
        i_z_obses = wm.rollout_from_z(z=cur_z_obs_0, act=action)

# GDPlanner.plan likewise encodes once before its opt_steps descent steps, not once per step
```

## Parity

Success is identical, not merely close. All four patch-encoder cells have the
same rate at every seed and the same per-replan `n_active` sequence.

Output is exact in open loop with CEM but not in closed loop. At seed 100 and
full precision, mean final `state_dist` is 86.3157 against 87.3060, a relative
difference of 1.1e-02. The cause is batch shape, because the encoder's output
depends on how many images are encoded together. Batches of 7 to 50 match a
batch of 200 exactly, but **a batch of 4 does not**. Padding a batch of 4 up to
200 and slicing it back reproduces the old result exactly.

Only the 4 episodes that never succeed are affected, over the last ten replans,
where the active set has shrunk to 4. No batch-statistics normalisation layer
is active, the model is in eval mode, and an awkward memory layout leaves the
rollout unchanged. Numerical agreement with GD was not analysed.

In one seed of the pooled-encoder instrumented pass, the recorded objective was
bitwise equal in two of four cells.

| cell | baseline | this arm | |
| --- | --- | --- | --- |
| closed loop, GD | 3.466982364654541 | 3.466982364654541 | **bitwise equal** |
| open loop, GD | 25.09705352783203 | 25.09705352783203 | **bitwise equal** |
| closed loop, CEM | 0.13651 | 0.12354 | differs ~10% |
| open loop, CEM | 0.39905 | 0.40043 | differs ~0.3% |

Equal objectives in 2 cells at 1 seed do not establish equivalent trajectories
or outcomes. The CEM mismatch is material, not rounding, and unexplained, and
the order of random draws is a possible cause that was not tested.

## Patch-encoder results

These cells use the PushT workload and the `main` baseline of the
[measurement protocol](measurement_protocol.md#patch-encoder-setup).

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 22.10 (**−5.1%**) | +16 MB |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72, identical | 2.88 → 2.81 (−2.3%) | +16 MB |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.13 (**−5.0%**) | +16 MB |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 2.77 (−2.6%) | +16 MB |

CEM gains more than GD because it scores 200 candidates per replan, so the
repeated encoding is a bigger share of its work. A GD replan is about 8x
cheaper to begin with.

![latent-entry rollout, patch encoder](assets/patch_encode_once.png)

*Seconds per episode-replan (log scale) and mean success rate, with seeds as
dots. Memory is not plotted, because it changes by only +16 MB.*

The totals are workload-matched, because both arms plan the same number of
episode-replans in every cell.

| Cell | episode-replans, `main` → this | total planning, `main` → this |
| --- | --- | --- |
| closed loop, CEM | 386 → 386 | 149.9 → 142.3 min |
| closed loop, GD | 492 → 492 | 23.6 → 23.0 min |
| open loop, CEM | 50 → 50 | 19.4 → 18.4 min |
| open loop, GD | 50 → 50 | 2.4 → 2.3 min |

### Other logged metrics

Values are three-seed means, and lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.33 | 44.99 → 42.68 | 0.084 → 0.084 | 13.79 → 13.71 GB |
| closed loop, GD | 50.86 → 50.86 | 0.707 → 0.691 | 1.218 → 1.218 | 46.57 → 46.57 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 110.7 | 0.170 → 0.170 | 13.79 → 13.71 GB |
| open loop, GD | 47.10 → 47.10 | 1.423 → 1.386 | 13.053 → 13.053 | 46.57 → 46.57 GB |

Final planning loss matches to three decimals everywhere. `state_dist` matches
to two decimals except in closed loop with CEM, where the drift comes from the
already-failed episodes traced under [Parity](#parity).

Peak memory and peak reserved measure different things. Peak memory is
`torch.cuda.max_memory_allocated()`, the most memory held by live tensors.
Peak reserved is `torch.cuda.max_memory_reserved()`, which includes freed
memory the allocator keeps cached. Peak reserved can fall while peak memory
rises, as in the CEM cells here.

### Timing spread across seeds

| Cell | `main` per seed | this change per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 22.106/22.090/22.095 | 0.1% / 0.0% | −5.1% |
| closed loop, GD | 2.882/2.874/2.870 | 2.818/2.804/2.803 | 0.2% / 0.3% | −2.3% |
| open loop, CEM | 23.313/23.295/23.292 | 22.116/22.193/22.093 | 0.0% / 0.2% | −5.0% |
| open loop, GD | 2.835/2.853/2.849 | 2.788/2.763/2.764 | 0.3% / 0.5% | −2.6% |

The smallest gain, 2.3% for closed loop with GD, is about 26x the largest
re-run difference of 0.089%. That figure is a selected maximum from CEM cells,
and GD's own re-run agreement is unmeasured
([Repeatability](measurement_protocol.md#repeatability)). Treat the GD gains of
about 2% as clear in direction but not tightly bounded.

## Pooled-encoder results

The baseline here is the unchanged pooled arm, at the same commit and with no
flag ([Pooled encoder](measurement_protocol.md#pooled-encoder)).

![latent-entry rollout against baseline](assets/pooled_encode_once.png)

*Seconds per episode planned (log scale), peak memory and mean success rate,
baseline against the latent-entry rollout, with seeds as dots.*

| cell | s/episode off → on | speed | peak GB off → on | success off → on |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → **0.1824** | **7.16x** | 1.070 → **0.500** | 0.520 → 0.553 |
| open loop, CEM | 1.3387 → **0.2072** | **6.46x** | 1.070 → **0.500** | 0.193 → 0.193 |
| closed loop, GD | 0.1664 → 0.1405 | 1.18x | 0.509 → 0.508 | 0.567 → 0.567 |
| open loop, GD | 0.1282 → 0.1252 | inside floor | 0.509 → 0.500 | 0.207 → 0.207 |

The CEM cells gain the most, and their peak memory falls from 1.070 to 0.500
GB. Open loop with GD speeds up by 1.02x, inside that cell's 9.95% floor, so it
is not a result.

The single-seed
[instrumented pass](measurement_protocol.md#timed-grid-and-instrumented-pass)
agrees in direction.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 7.16x | 7.43x |
| closed loop, GD | 1.18x | 1.03x |
| open loop, CEM | 6.46x | 6.73x |
| open loop, GD | 1.02x | 1.25x |

## Caveats

- Peak memory rises by 16 MB. The cached latent, held for the length of a
  plan, is the likely cause, but this was not measured.
- Closed-loop output is not bit-exact, because encoder output depends on batch
  size ([Parity](#parity)).
- Pooled open loop with CEM met the 64-CPU host on 2 of 3 runs, against 0 for
  the baseline. That imbalance may confound the cell, and its direction and
  size were not established.

## Reproduction

The patch-encoder tables compare `main` against
[`4239510`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/4239510e4e83efcb25cb233a98f65bf9b7592546),
*Encode the starting frames once per plan, not once per candidate*. Run the
[re-run commands](measurement_protocol.md#re-run-commands) at both commits.
There is no flag to add.

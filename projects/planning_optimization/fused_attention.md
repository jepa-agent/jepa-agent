# Fused attention

In evaluation and planning, the world-model predictor computes attention with
one call to PyTorch's fused scaled dot-product attention (SDPA) in place of
four hand-written steps. The maths is the same.

On the patch encoder, planning takes about a third less time and half to
two-thirds less memory in every cell, with success unchanged.

## Usage

Fused attention is always on in evaluation and planning and has no flag.
Training keeps the hand-written steps, because the fused kernel under bf16
collapses stop-gradient training (#135).

```python
# Attention.forward in jepa_agent/models/predictors/vit.py; mask is bool, True = may attend
if self.training:  # explicit attention, in four steps
    dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # scores
    dots = dots.masked_fill(~mask, float("-inf"))              # mask
    attn = self.dropout(self.attend(dots))                     # normalise (softmax)
    out = torch.matmul(attn, v)                                # weight the values
else:  # evaluation and planning
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
```

In the measured setup, PyTorch picks the memory-efficient SDPA backend for the
predictor at both fp32 and bf16.

## Parity

Success is unchanged in all four patch-encoder cells, and the CEM cells match
seed for seed. On the pooled encoder, success is unchanged except in closed
loop with GD, which moves from 0.567 to 0.553.

At the kernel, the fused and manual outputs differ by at most **1.2e-07** in
fp32, the maximum over the tensors in
`test_fused_attention_matches_the_manual_computation`. In bf16 the same
comparison gives about **3.4e-03**, so the fp32 figure says nothing about
reduced precision.

The table gives the relative difference in mean final `state_dist` against
`main`, at seed 100 only.

| Planner | How it uses the model | open loop | closed loop |
|---|---|---|---|
| CEM | forward only | 1.5e-08 | 1.7e-09 |
| GD | differentiates through it | **5.3e-03** | **2.9e-02** |

A likely reason for the GD gap, not tested, is that GD differentiates through
the model 100 times per plan, so a small difference enters every step.

## Patch-encoder results

These cells use the PushT workload and the `main` baseline of the
[measurement protocol](measurement_protocol.md#patch-encoder-setup), at full
precision (fp32).

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 15.90 (**−31.7%**) | 13.2 → 4.0 GB (**−69.3%**) |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → 0.80/0.68/0.72 | 2.88 → 1.91 (**−33.6%**) | 44.1 → 20.9 GB (**−52.6%**) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 15.94 (**−31.6%**) | 13.2 → 4.0 GB (**−69.4%**) |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 1.88 (**−33.9%**) | 44.1 → 20.9 GB (**−52.6%**) |

GD's peak drops by about 23 GB, which leaves room for more candidates or a
smaller card.

![fused attention, patch encoder](assets/patch_sdpa.png)

*Seconds per episode-replan (log scale), peak memory and mean success rate,
`main` against fused attention, with seeds as dots.*

Closed loop with GD is not workload-matched, because the two arms plan
different numbers of episode-replans. Read that row's total as cost, not as a
speed comparison.

| Cell | episode-replans, `main` → this | total planning, `main` → this |
| --- | --- | --- |
| closed loop, CEM | 386 → 386 | 149.9 → 102.4 min |
| closed loop, GD | 492 → 489 | 23.6 → 15.6 min |
| open loop, CEM | 50 → 50 | 19.4 → 13.3 min |
| open loop, GD | 50 → 50 | 2.4 → 1.6 min |

### Other logged metrics

Values are three-seed means, and lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 30.71 | 0.084 → 0.084 | 13.79 → 4.46 GB |
| closed loop, GD | 50.86 → 52.68 | 0.707 → 0.467 | 1.218 → 1.239 | 46.57 → 21.33 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 79.7 | 0.170 → 0.170 | 13.79 → 4.46 GB |
| open loop, GD | 47.10 → 47.24 | 1.423 → 0.940 | 13.053 → 12.883 | 46.57 → 21.32 GB |

GD moves slightly in both directions, which fits the numerical divergence
under [Parity](#parity) rather than a trend in quality.

### Timing spread across seeds

| Cell | `main` per seed | this change per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 15.901/15.896/15.895 | 0.1% / 0.0% | −31.7% |
| closed loop, GD | 2.882/2.874/2.870 | 1.907/1.917/1.901 | 0.2% / 0.4% | −33.6% |
| open loop, CEM | 23.313/23.295/23.292 | 15.909/15.909/15.988 | 0.0% / 0.3% | −31.6% |
| open loop, GD | 2.835/2.853/2.849 | 1.867/1.886/1.887 | 0.3% / 0.6% | −33.9% |

The effect is far larger than the largest re-run difference of 0.089%
([Repeatability](measurement_protocol.md#repeatability)) and the cross-seed
spread.

## Pooled-encoder results

The baseline here is the unchanged pooled arm, at the same commit and with no
flag ([Pooled encoder](measurement_protocol.md#pooled-encoder)).

![fused attention against baseline](assets/pooled_sdpa.png)

*Seconds per episode planned (log scale), peak memory and mean success rate,
baseline against fused attention, with seeds as dots.*

| cell | s/episode off → on | speed | worst pair | threshold (2x) | verdict |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3384 | 0.98x | 0.26% | 0.52% | outside the floor |
| open loop, CEM | 1.3387 → 1.3485 | 0.99x | 0.61% | 1.22% | marginal |
| closed loop, GD | 0.1664 → **0.1269** | **1.31x** | 3.00% | 6.00% | outside the floor |
| open loop, GD | 0.1282 → **0.1058** | **1.21x** | 9.95% | 19.9% | marginal |

Peak memory is unchanged, at 1.070 GB in the CEM cells and 0.509 GB in the GD
cells.

The result splits by planner, which the patch measurements did not show. With
CEM the change is a small slowdown, not a null result. Open loop with GD at
1.21x is marginal, and it falls on either side of the threshold depending on
the ratio orientation.

This predictor attends over 3 tokens, against 588 on the patch encoder. That
fits the CEM result but not the GD one, since both planners see the same 3
tokens.

The single-seed
[instrumented pass](measurement_protocol.md#timed-grid-and-instrumented-pass)
agrees in direction.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.98x | 0.98x |
| closed loop, GD | 1.31x | 1.17x |
| open loop, CEM | 0.99x | 1.00x |
| open loop, GD | 1.21x | 1.40x |

## Caveats

Reduced precision on top of this change costs GD success. Both arms below ran
on one branch that carries this change, so precision is the only difference.
The runs are closed loop with 50 episodes, paired within seed.

| planner | full precision | reduced precision | paired change |
| --- | --- | --- | --- |
| CEM | 0.94 / 0.94 / 0.88 | 0.94 / 0.98 / 0.88 | **+0.013** |
| GD | 0.78 / 0.72 / 0.70 | 0.66 / 0.68 / 0.66 | **-0.067** |

Success rate at seeds 100 / 101 / 102.

GD is lower in all three seed pairs, which is suggestive and no more, since a
two-sided sign test on three pairs gives 0.25. The result matches the GD drop
in [Reduced precision (autocast)](reduced_precision.md) but is not independent
of it. The reduced-precision speed-up survives the kernel change, with runs
taking 99 → 25 min with CEM and 16 → 5 min with GD.

## Reproduction

The patch-encoder tables compare `main` against
[`47f747d`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/47f747d11a3d07c071a3be43f849cc186c8ba10d),
*Use the fused attention kernel in the predictor*. Run the
[re-run commands](measurement_protocol.md#re-run-commands) at both commits.
There is no flag to add.

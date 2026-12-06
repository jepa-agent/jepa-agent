# Reduced precision (full cast)

With `planner.precision=bf16-full`, the planner plans with a bf16 copy of the
world model and casts its inputs to bf16. It saves more time than
[autocast](reduced_precision.md) and **roughly halves peak memory where
autocast slightly raises it**. It also recorded the lowest success with the
gradient planner, 0.733 → 0.673.

## Usage

Set `planner.precision=bf16-full` to turn it on for the CEM or GD planner. The
default is `fp32`, and training is untouched. The setting works on CUDA only,
and on another device the planner logs a warning and runs in fp32. Autocast is
skipped under the full cast, because the weights are already bf16, so the two
modes are alternatives rather than additions.

The world model is shared with reporting and test-time adaptation, which feed
it fp32. The planner therefore plans with a private bf16 copy and leaves the
shared model in fp32. The copy is refreshed from the shared model at every
plan, so adaptation reaches it. Keeping the fp32 original costs about one
model's size, 0.22 GB for this checkpoint.

```python
# BasePlanner in jepa_agent/planning/planners/base.py, trimmed
# _init_acceleration, from the planner's constructor
self._full_bf16 = precision == "bf16-full" and on_cuda
if self._full_bf16:
    self._source_wm = self.wm                                    # the shared fp32 model
    self.wm = copy.deepcopy(self._source_wm).to(torch.bfloat16)  # the private bf16 copy

# _refresh_full_cast, the first call in every plan()
if getattr(self, "_full_bf16", False):
    with torch.no_grad():
        self.wm.load_state_dict(self._source_wm.state_dict(), strict=True)
# encode and rollout inputs then pass through _cast_in, which casts floating-point tensors to bf16
```

| | |
|---|---|
| **Turn it on when** | planning memory is the binding constraint, or throughput is and the search planner is in use. It is the only setting here that reduces the footprint |
| **Leave it off when** | the run is a reported result or a baseline others compare against |
| **You gain** | 64–66% less planning time; roughly half the peak memory |
| **You pay** | a second copy of the model in memory, ~0.22 GB here |
| **You may pay** | gradient-planner success: 0.733 → 0.673 here. The search planner showed no cost |
| **Setup cost** | none: one config value, no build step, no first-call penalty |

## Parity

GD loses 0.060 in success and CEM gains 0.007. The GD drop is the expected
direction for reduced precision, and it is larger than autocast's 0.033. The
section below explains why the gradient planner pays and the search planner
does not. Success differences are reported as measured
([Success differences](measurement_protocol.md#success-differences)).

### Planner sensitivity to the cast

Both bf16 settings cost success with GD, and neither does with CEM. The
difference follows from how each planner uses the numbers.

CEM only needs an ordering. It scores 200 candidates and keeps the best 30, so
a rounded score changes the outcome only when the error exceeds the gap at the
elite cut. Swapping two nearly identical candidates there barely moves the next
sampling distribution.

GD consumes the gradient itself. Reduced precision changes the activations
that the gradient is formed through, so it shifts the *descent direction*
rather than a comparison, at each of 100 sequential updates. The direction
matters more than the scale. Adam normalises by its own moment estimates, so a
uniformly rescaled gradient costs little, but a slightly rotated one does not.

bf16 keeps fp32's exponent range, and its relative precision is roughly
constant, so small gradient components are not preferentially lost. The damage
comes from three sources. Gradients are formed through activations and weights
that are already rounded. Cancellation occurs where two close values are
differenced. Small updates are added to much larger values.

The full cast costs more than autocast because casting the parameters rounds
more of the path the gradient flows through. The optimiser is not the cause.
The action tensor stays an fp32 leaf, so Adam's moments and the update run in
fp32, and only a bf16 copy enters the rollout. Drops of this size are what a
25-step nonlinear rollout, optimised for 100 steps at this learning rate, would
be expected to show.

## Results

This page uses the PushT closed-loop workload of the
[measurement protocol](measurement_protocol.md#patch-encoder-setup), but its
baseline is the same checkout at `planner.precision=fp32`, not `main`. The
numbers therefore isolate the cast itself.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.927 (+0.007) | 0.88/0.92/0.96 → 0.88/0.94/0.96 | 23.29 → 8.35 (**−64.1%**) | 13.2 → 6.7 GB (**−49.2%**) |
| MPC, GD | 0.733 → 0.673 (**−0.060**) | 0.70/0.72/0.78 → 0.66/0.68/0.68 | 2.87 → 0.97 (**−66.1%**) | 44.1 → 22.1 GB (**−49.9%**) |

### Comparison with autocast

Each column is measured against its own fp32 baseline.

| | autocast (`bf16`) | full cast (`bf16-full`) |
|---|---|---|
| commit, each against its own fp32 baseline | [`dd029b8`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/dd029b8) | [`ac74862`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/ac74862) |
| success, CEM | 0.920 → 0.913 (−0.007) | 0.920 → **0.927** (+0.007) |
| success, GD | 0.733 → 0.700 (−0.033) | 0.733 → **0.673** (−0.060) |
| s / replan, CEM | 23.30 → 10.77 (−53.8%) | 23.29 → **8.35** (−64.1%) |
| s / replan, GD | 2.88 → 1.30 (−54.9%) | 2.87 → **0.97** (−66.1%) |
| peak memory, CEM | 13.2 → 13.7 GB (**+4.0%**) | 13.2 → **6.7** GB (−49.2%) |
| peak memory, GD | 44.1 → 48.4 GB (**+9.8%**) | 44.1 → **22.1** GB (−49.9%) |
| extra model in memory | no | the fp32 original, ~0.22 GB |

The full cast is ahead on time and memory in every cell, and behind on
gradient-planner success.

On the real checkpoint at batch 8, peak memory is **fp32 0.372 GB, autocast
0.386 GB, full cast 0.252 GB**. Autocast raises the footprint, and casting the
parameters reverses that. A likely reason, not confirmed, is that autocast
converts a chosen set of operations and leaves the rest in fp32, so converted
values can be held alongside their fp32 sources. Confirming it would need
allocation profiling.

## Caveats

- The memory figures were measured with the cast applied to the shared model,
  before the private copy existed. With the copy, peak memory is higher by
  about 0.22 GB.
- With GD the full cast did more work, not less. It left more episodes active,
  540 episode-replans against the control's 492, which fits its lower success,
  so it is not credited for planning it skipped.
- Peak memory is a maximum, not a mean.
- Only closed loop was run, with no open-loop cells. The setting is untested at
  other scales, with one checkpoint, one environment and one card.

## Reproduction

Both columns come from commit
[`ac74862`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/ac74862),
and only the precision value changes. Run the closed-loop
[re-run commands](measurement_protocol.md#re-run-commands) at that commit,
adding `planner.precision=bf16-full` for the full cast and
`planner.precision=fp32` for the control.

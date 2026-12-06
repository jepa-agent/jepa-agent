# Compiled predictor

The planner can compile the world model's predictor once with `torch.compile`
and reuse the compiled version for every planning rollout. It pays off when one
process plans many times, and it makes a single plan much slower.

## Usage

Set `planner.compile=true` to turn it on for the CEM or GD planner. The default
is `false`.

```python
# BasePlanner._init_compile in jepa_agent/planning/planners/base.py, from the planner's constructor
predictor = getattr(self.wm, "predictor", None)
if not compile or predictor is None:
    return
self.predictor = torch.compile(predictor, dynamic=True)  # compiled at its first call
# the planner keeps the wrapper and hands it to each rollout (GDPlanner.plan shown);
# the shared world model's own predictor stays uncompiled
self.wm.rollout_from_z(z=z_obs_0, act=self._cast_in(actions), predictor=self.predictor)
```

A compilation failure raises an error instead of falling back to uncompiled
execution.

| | |
|---|---|
| **Turn it on when** | closed loop with many replans, long evaluation sweeps, anything where one process plans many times. The more planning calls, the better it looks |
| **Leave it off when** | open loop with GD, the one cell that regresses (61.9% slower), and anything latency-sensitive at start-up. Open loop with CEM is still 4.5% faster and 32.8% lighter, so the planner decides, not "open loop" alone |
| **You gain** | 10% less time and **33% less memory** in closed loop + CEM; 6% time in closed loop + GD |
| **You pay** | a start-up cost: GD's first replan runs at 1.93x the later-replan rate, CEM's at 1.07x |
| **Setup cost** | a build-time dependency the other changes do not need, plus compilation time at first use |

## Parity

No clear degradation in success was observed. Success moves by +0.007 in closed
loop with GD, by −0.007 in open loop with GD and by 0.000 elsewhere. Both
nonzero moves are under their
[reference values](measurement_protocol.md#success-differences), which do not
establish equivalence. Treat the option as a throughput decision, not as proof
that quality is untouched. On the pooled encoder, success is identical to the
baseline in all four cells.

Running the compiled-predictor commit with `planner.compile=false` reproduces
`main` in closed loop, so the deltas come from the flag and not from other
code. The open-loop rows rest on the comparison with `main` alone.

| | CEM | GD |
|---|---|---|
| success | 0.920 vs 0.920 | 0.733 vs 0.733 |
| s / episode-replan | 23.29 vs 23.27 | 2.88 vs 2.88 |
| peak memory | 13.2 vs 13.2 GB | 44.1 vs 44.1 GB |

## Patch-encoder results

These cells use the PushT workload and the `main` baseline of the
[measurement protocol](measurement_protocol.md#patch-encoder-setup).
Compilation took effect in every cell, with no fallbacks and no recompilation
part-way through a run.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 20.97 (**−10.0%**) | 13.2 → 8.9 GB (**−32.8%**) |
| closed loop, GD | 0.733 → 0.740 (+0.007) | 0.78/0.70/0.72 → 0.74/0.76/0.72 | 2.88 → 2.70 (−6.1%) | 44.1 → 42.1 GB (−4.5%) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.25 (−4.5%) | 13.2 → 8.9 GB (**−32.8%**) |
| open loop, GD | 0.533 → 0.527 (−0.007) | 0.58/0.48/0.54 → 0.56/0.48/0.54 | 2.85 → 4.61 (**+61.9% SLOWER**) | 44.1 → 42.1 GB (−4.5%) |

![compiled predictor, patch encoder](assets/patch_compile.png)

*Seconds per episode-replan (log scale), peak memory and mean success rate,
`main` against the compiled predictor, with seeds as dots.*

### First-call and settled cost

The table gives three-seed means in s / active episode-replan, the unit of the
results table, not the latency of a whole call.

| Cell | First replan | Later replans | Ratio |
|---|---|---|---|
| closed loop, GD | 4.75 s | 2.46 s | **1.93x** |
| closed loop, CEM | 22.29 s | 20.77 s | 1.07x |
| open loop, GD | 4.61 s | — (one replan) | — |
| open loop, CEM | 22.25 s | — (one replan) | — |

The ratio mixes compilation with batch size. The first replan plans all 50
episodes, and later replans plan fewer as episodes retire. So 1.93x is the
observed ratio of the cold call to later calls, not a clean measure of
compilation overhead.

### Other logged metrics

Values are three-seed means, and lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 40.51 | 0.084 → 0.084 | 13.79 → 10.42 GB |
| closed loop, GD | 50.86 → **49.51** | 0.707 → 0.657 | 1.218 → 1.148 | 46.57 → 42.84 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 111.2 | 0.170 → 0.170 | 13.79 → 10.41 GB |
| open loop, GD | 47.10 → 47.58 | 1.423 → 2.304 | 13.053 → 13.192 | 46.57 → 42.84 GB |

CEM matches on every quality metric at the precision shown. GD moves slightly
in both directions, within the spread between seeds. Reserved memory falls with
allocated memory, so the memory saving is real. Time per optimisation round
rises in open loop with GD and falls in every other cell.

### Timing spread across seeds

| Cell | off, per seed | on, per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 20.976/21.003/20.934 | 0.1% / 0.2% | −10.0% |
| closed loop, GD | 2.882/2.874/2.870 | 2.695/2.689/2.713 | 0.2% / 0.5% | −6.1% |
| open loop, CEM | 23.313/23.295/23.292 | 22.264/22.242/22.236 | 0.0% / 0.1% | −4.5% |
| open loop, GD | 2.835/2.853/2.849 | 4.659/4.670/4.495 | 0.3% / 2.1% | **+61.9%** |

The 61.9% regression and the 10.0% gain sit far above any measured dispersion.
The gains of 4.5% and 6.1% are clear in direction but less tightly bounded,
because the 0.089% re-run figure is a selected maximum over CEM pairs and GD
re-run agreement is unmeasured
([Repeatability](measurement_protocol.md#repeatability)).

## Pooled-encoder results

The baseline here is the unchanged pooled arm at the same commit, and the arm
adds `planner.compile=true`
([Pooled encoder](measurement_protocol.md#pooled-encoder)).

![compiled predictor against baseline](assets/pooled_compile.png)

*Seconds per episode planned (log scale), peak memory and mean success rate,
baseline against the compiled predictor, with seeds as dots.*

| cell | end to end off → on | speed | excluding first replan | speed | first replan / settled |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3795 | 0.95x | 1.3041 → 1.2960 | 1.01x | 1.89x |
| closed loop, GD | 0.1664 → 0.2560 | 0.65x | 0.1680 → **0.1043** | **1.61x** | **19.6x** |
| open loop, CEM | 1.3387 → 2.4245 | 0.55x | one replan | — | — |
| open loop, GD | 0.1282 → **1.9952** | **0.06x** | one replan | — | — |

Peak memory and success are unchanged in every cell, with peak memory at 1.070
GB for CEM and 0.509 GB for GD. The patch encoder, by contrast, used about a
third less memory in the CEM cells.

The two speed columns answer different questions. The end-to-end column is
what a fresh process pays, and it decides whether to adopt the option. The
column without the first replan shows settled behaviour, where closed loop with
GD runs at 1.61x. Open loop has nothing to amortise, since it plans once,
which fits the 0.06x.

The single-seed
[instrumented pass](measurement_protocol.md#timed-grid-and-instrumented-pass)
agrees in direction.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.95x | 0.92x |
| closed loop, GD | 0.65x | 0.42x |
| open loop, CEM | 0.55x | 0.45x |
| open loop, GD | 0.06x | 0.06x |

## Caveats

**Open loop with GD is 61.9% slower than on `main`.** Both sides of that
comparison are a single replan over the same 50 episodes. The likely reason is
that closed loop has up to nineteen further replans to amortise the start-up
cost and open loop has none. That account is not demonstrated, because the
cold-call comparison is confounded by batch size, but the regression does not
depend on it. Planning once and stopping is a real way to use the planner, so
the open-loop rows stay in the results.

## Reproduction

The patch-encoder tables compare `main` against
[`c47b29d`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c47b29d4f53d7d018c85714802417f4a02ee4e4b),
*Opt-in torch.compile of the predictor, isolated*. Run the
[re-run commands](measurement_protocol.md#re-run-commands) at both commits, and
add `planner.compile=true` for the compiled arm. To separate the first call
from the settled cost, use the per-replan timings in `per_iter_logs.json`.
Differencing whole-process totals across runs does not measure it.

# Planning optimization

This project collects engineering changes that make planning evaluation cheaper
without changing the evaluation protocol. The changes ship in `src/jepa_agent/`,
and this folder holds one write-up per change. Each write-up says how to turn
the change on, whether it changes results, what it saves and how to re-run the
benchmark. These are internal engineering notes.

| change | switch | write-up |
|---|---|---|
| Active-set planning: plan only the episodes still running | always on | [active_set_planning.md](active_set_planning.md) |
| Fused attention in the world-model predictor | always on | [fused_attention.md](fused_attention.md) |
| Encode the starting observation once per plan | always on | [encode_start_once.md](encode_start_once.md) |
| Compiled predictor | `planner.compile=true` | [compiled_predictor.md](compiled_predictor.md) |
| Reduced precision, autocast | `planner.precision=bf16` | [reduced_precision.md](reduced_precision.md) |
| Reduced precision, full cast | `planner.precision=bf16-full` | [full_cast_precision.md](full_cast_precision.md) |

[measurement_protocol.md](measurement_protocol.md) gives the shared setup,
timing metric, noise floor and re-run commands. If you re-run the active-set
benchmark, `plot_time_per_replan.py` draws the per-replan timing figure from
the `per_iter_logs.json` files each run leaves behind.

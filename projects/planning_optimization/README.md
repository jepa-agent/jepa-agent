# Planning optimization

This project collects engineering changes to the planning loop (`jepa_agent.agents`)
that make evaluation cheaper without changing the evaluation protocol. The library
changes ship in `src/jepa_agent/`, and this folder holds one write-up per change. Each
write-up gives the design, the benchmark behind it and the commands to re-run that
benchmark. These are internal engineering notes.

| change | write-up |
|---|---|
| Active-set planning — plan only the episodes still running | [active_set_planning.md](active_set_planning.md) |
| Fused attention in the world-model predictor | [fused_attention.md](fused_attention.md) |
| Encode the starting observation once per plan | [encode_start_once.md](encode_start_once.md) |
| Compiling the predictor (opt-in) | [compiled_predictor.md](compiled_predictor.md) |
| Reduced-precision planning, autocast (opt-in) | [reduced_precision.md](reduced_precision.md) |
| Reduced-precision planning, whole-model cast (opt-in) | [full_cast_precision.md](full_cast_precision.md) |

[measurement_protocol.md](measurement_protocol.md) describes the baseline, the timing
metric and the noise floor that the write-ups share. `plot_time_per_replan.py` draws
the per-replan timing figure from the `per_iter_logs.json` files that a benchmark run
leaves behind.

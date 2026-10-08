# Planning optimization

Engineering changes to the planning loop (`jepa_agent.agents`) that make
evaluation cheaper without changing the protocol. Each change gets one
write-up with the design, the benchmark that motivated it, and how to re-run
that benchmark. Status: internal; the library changes ship in `src/jepa_agent/`.

| change | write-up |
|---|---|
| Active-set planning — plan only the episodes still running | [active_set_planning.md](active_set_planning.md) |
| Fused attention in the world-model predictor | [fused_attention.md](fused_attention.md) |
| Encode the starting observation once per plan | [encode_start_once.md](encode_start_once.md) |
| Compiling the predictor (opt-in) | [compiled_predictor.md](compiled_predictor.md) |
| Reduced-precision planning, autocast (opt-in) | [reduced_precision.md](reduced_precision.md) |
| Reduced-precision planning, whole-model cast (opt-in) | [full_cast_precision.md](full_cast_precision.md) |

`plot_time_per_replan.py` renders the per-replan timing figure from the
`per_iter_logs.json` files a benchmark run leaves behind.

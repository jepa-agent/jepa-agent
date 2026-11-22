# Reversals, escape and mixture exploration sweep

Physics only, no renderer: 20,000 raw env steps per run, seeds 0 and 1, U-maze and medium, uniform walls, maze scale 2. Each raw step has five 0.01-second physics ticks; 24 runs total (480,000 steps).

Hardware: Darwin arm64, CPU model unavailable in sandbox. Python 3.12.13, NumPy 2.5.1, MuJoCo 3.12.0. Runtime: 69.88 seconds wall time, 69.30 seconds user CPU, 0.41 seconds system CPU.

Command (environment includes NumPy and MuJoCo, with the project installed):

```bash
python scripts/reflex_sweep.py --steps 20000 --seeds 0 1 > docs/envs/pointmaze_drive_sweep.jsonl
```

Full run parameters and diagnostics: [JSONL](pointmaze_drive_sweep.jsonl). Policy and dynamics are described in [the toolkit guide](pointmaze_egocentric.md).

Drive restores the historical 0.01 forward→reverse / 0.04 reverse→forward target process and thrust innovation scale 0.12/√3, with signed mean ±0.6, AR 0.95, Student-t df 2 and reflection. Turn retains AR 0.85**(1/5) and innovation scale 0.0876. Reversing bounds are the environment default. Escape is optional and off by default. Mixtures select the sampler independently with probability 0.5 per uniformly sampled 50–200-step segment; adjacent segments may select the same sampler. Forward-only mixture uses forward-only environment and drive bounds. Reflex always generates nonnegative thrust, with reversing environment bounds in the reference.

## Contact, stalls and exploration

All shares below are percentages. Surface contact is clearance ≤0.02; solver contact is a native particle/wall contact. Stall share counts steps in low-speed runs of at least 20 steps; low-speed share counts every speed <0.1 step. Longest stall is the longest consecutive low-speed run in raw steps. Entropy is normalized cell occupancy entropy; coverage is visited walkable cells. Reverse share is velocity opposite heading among all moving steps (speed ≥0.1), including near walls. These are collection diagnostics, not planning success.

| Maze | Seed | Variant | Surface % | Solver % | Stall % | Low speed % | Longest | Entropy | Coverage % | Reverse % |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| u_maze | 0 | drive | 55.50 | 36.05 | 9.35 | 31.23 | 49 | 0.992 | 100.0 | 30.24 |
| u_maze | 0 | drive_escape | 46.33 | 29.17 | 0.62 | 25.07 | 54 | 0.988 | 100.0 | 36.99 |
| u_maze | 0 | mixture_forward | 34.26 | 22.30 | 6.21 | 19.00 | 60 | 0.993 | 100.0 | 2.40 |
| u_maze | 0 | mixture_reverse | 28.66 | 17.80 | 4.06 | 15.90 | 60 | 0.993 | 100.0 | 13.38 |
| u_maze | 0 | mixture_reverse_escape | 25.93 | 16.10 | 0.10 | 14.44 | 20 | 0.993 | 100.0 | 16.72 |
| u_maze | 0 | reflex_drive | 2.80 | 0.83 | 0.12 | 1.98 | 24 | 0.994 | 100.0 | 0.57 |
| u_maze | 1 | drive | 52.94 | 33.72 | 7.13 | 28.87 | 59 | 0.963 | 100.0 | 30.04 |
| u_maze | 1 | drive_escape | 46.21 | 29.12 | 0.15 | 24.91 | 30 | 0.991 | 100.0 | 36.82 |
| u_maze | 1 | mixture_forward | 33.61 | 22.31 | 7.66 | 19.08 | 72 | 0.998 | 100.0 | 2.30 |
| u_maze | 1 | mixture_reverse | 28.32 | 17.50 | 3.92 | 15.88 | 53 | 0.995 | 100.0 | 14.22 |
| u_maze | 1 | mixture_reverse_escape | 25.00 | 14.90 | 0.18 | 13.86 | 37 | 0.993 | 100.0 | 17.90 |
| u_maze | 1 | reflex_drive | 2.77 | 0.86 | 0.00 | 1.90 | 13 | 0.995 | 100.0 | 0.52 |
| medium | 0 | drive | 50.42 | 32.50 | 9.25 | 28.56 | 52 | 0.965 | 100.0 | 30.04 |
| medium | 0 | drive_escape | 40.83 | 25.91 | 0.12 | 21.95 | 24 | 0.902 | 100.0 | 35.40 |
| medium | 0 | mixture_forward | 29.84 | 19.86 | 5.26 | 16.65 | 50 | 0.989 | 100.0 | 2.03 |
| medium | 0 | mixture_reverse | 26.52 | 16.75 | 3.62 | 14.89 | 76 | 0.980 | 100.0 | 14.04 |
| medium | 0 | mixture_reverse_escape | 22.36 | 14.03 | 0.40 | 12.23 | 51 | 0.991 | 100.0 | 16.31 |
| medium | 0 | reflex_drive | 2.76 | 0.78 | 0.00 | 1.47 | 14 | 0.988 | 100.0 | 0.58 |
| medium | 1 | drive | 50.84 | 32.62 | 6.88 | 28.33 | 55 | 0.933 | 100.0 | 29.55 |
| medium | 1 | drive_escape | 43.64 | 27.62 | 0.61 | 23.73 | 33 | 0.883 | 88.5 | 36.35 |
| medium | 1 | mixture_forward | 32.07 | 21.90 | 7.97 | 18.85 | 56 | 0.975 | 100.0 | 2.16 |
| medium | 1 | mixture_reverse | 24.30 | 14.88 | 3.29 | 13.37 | 47 | 0.989 | 100.0 | 14.56 |
| medium | 1 | mixture_reverse_escape | 21.94 | 13.33 | 0.43 | 11.96 | 33 | 0.978 | 100.0 | 17.20 |
| medium | 1 | reflex_drive | 2.38 | 0.80 | 0.15 | 1.54 | 30 | 0.984 | 100.0 | 0.29 |

## Speed quantiles

| Maze | Seed | Variant | Min | p50 | p95 | p99 | Max |
|---|---:|---|---:|---:|---:|---:|---:|
| u_maze | 0 | drive | 0.000 | 0.623 | 5.526 | 7.081 | 8.393 |
| u_maze | 0 | drive_escape | 0.000 | 0.958 | 5.558 | 7.196 | 8.936 |
| u_maze | 0 | mixture_forward | 0.000 | 2.076 | 6.066 | 7.172 | 8.660 |
| u_maze | 0 | mixture_reverse | 0.000 | 1.996 | 5.954 | 7.094 | 8.942 |
| u_maze | 0 | mixture_reverse_escape | 0.000 | 2.126 | 6.013 | 7.176 | 9.065 |
| u_maze | 0 | reflex_drive | 0.000 | 2.964 | 6.174 | 7.089 | 8.301 |
| u_maze | 1 | drive | 0.000 | 0.786 | 5.705 | 7.216 | 8.735 |
| u_maze | 1 | drive_escape | 0.000 | 1.008 | 5.583 | 7.081 | 8.794 |
| u_maze | 1 | mixture_forward | 0.000 | 2.143 | 6.036 | 7.153 | 8.396 |
| u_maze | 1 | mixture_reverse | 0.000 | 1.997 | 5.952 | 7.032 | 8.512 |
| u_maze | 1 | mixture_reverse_escape | 0.000 | 2.071 | 5.913 | 7.071 | 8.562 |
| u_maze | 1 | reflex_drive | 0.000 | 2.961 | 6.217 | 7.217 | 9.101 |
| medium | 0 | drive | 0.000 | 0.808 | 5.805 | 7.249 | 8.769 |
| medium | 0 | drive_escape | 0.000 | 1.155 | 5.844 | 7.330 | 9.048 |
| medium | 0 | mixture_forward | 0.000 | 2.344 | 6.359 | 7.515 | 8.731 |
| medium | 0 | mixture_reverse | 0.000 | 2.197 | 6.097 | 7.336 | 8.632 |
| medium | 0 | mixture_reverse_escape | 0.000 | 2.304 | 6.194 | 7.418 | 9.255 |
| medium | 0 | reflex_drive | 0.000 | 3.149 | 6.457 | 7.481 | 8.573 |
| medium | 1 | drive | 0.000 | 0.846 | 5.847 | 7.288 | 8.713 |
| medium | 1 | drive_escape | 0.000 | 1.108 | 5.820 | 7.239 | 8.902 |
| medium | 1 | mixture_forward | 0.000 | 2.302 | 6.241 | 7.395 | 9.249 |
| medium | 1 | mixture_reverse | 0.000 | 2.254 | 6.190 | 7.391 | 8.702 |
| medium | 1 | mixture_reverse_escape | 0.000 | 2.406 | 6.322 | 7.470 | 8.761 |
| medium | 1 | reflex_drive | 0.000 | 3.028 | 6.291 | 7.425 | 8.639 |

## Mixture shares and escape

Shares identify the underlying sampler even during escape overrides. Segment lengths below include completed segments only; the last executed segment can be truncated by the rollout budget. Escape releases on clearance >1.0 or the 40-step cap, and resets the stall counter before retrying. The random turn sign remains fixed during each attempt.

| Maze | Seed | Variant | Drive % | Reflex % | Segment min–max | Escape steps | Clearance exits | Cap exits |
|---|---:|---|---:|---:|---|---:|---:|---:|
| u_maze | 0 | drive_escape | 100.00 | 0.00 | — | 2046 | 214 | 0 |
| u_maze | 0 | mixture_forward | 51.75 | 48.24 | 50–200 | 0 | 0 | 0 |
| u_maze | 0 | mixture_reverse | 51.75 | 48.24 | 50–200 | 0 | 0 | 0 |
| u_maze | 0 | mixture_reverse_escape | 51.75 | 48.24 | 50–200 | 1009 | 113 | 0 |
| u_maze | 1 | drive_escape | 100.00 | 0.00 | — | 2165 | 233 | 0 |
| u_maze | 1 | mixture_forward | 50.52 | 49.48 | 50–200 | 0 | 0 | 0 |
| u_maze | 1 | mixture_reverse | 50.52 | 49.48 | 50–200 | 0 | 0 | 0 |
| u_maze | 1 | mixture_reverse_escape | 50.52 | 49.48 | 50–200 | 1104 | 111 | 0 |
| medium | 0 | drive_escape | 100.00 | 0.00 | — | 1824 | 191 | 0 |
| medium | 0 | mixture_forward | 51.75 | 48.24 | 50–200 | 0 | 0 | 0 |
| medium | 0 | mixture_reverse | 51.75 | 48.24 | 50–200 | 0 | 0 | 0 |
| medium | 0 | mixture_reverse_escape | 51.75 | 48.24 | 50–200 | 964 | 111 | 0 |
| medium | 1 | drive_escape | 100.00 | 0.00 | — | 1893 | 207 | 0 |
| medium | 1 | mixture_forward | 50.52 | 49.48 | 50–200 | 0 | 0 | 0 |
| medium | 1 | mixture_reverse | 50.52 | 49.48 | 50–200 | 0 | 0 | 0 |
| medium | 1 | mixture_reverse_escape | 50.52 | 49.48 | 50–200 | 818 | 95 | 0 |

## Action deciles

Raw executed actions, including escape overrides. Each vector is p0, p10, …, p100.

| Maze | Seed | Variant | Thrust deciles | Turn deciles |
|---|---:|---|---|---|
| u_maze | 0 | drive | -1.000, -0.401, -0.133, 0.040, 0.185, 0.318, 0.441, 0.563, 0.685, 0.828, 1.000 | -1.000, -0.664, -0.453, -0.281, -0.126, 0.018, 0.165, 0.311, 0.473, 0.674, 0.999 |
| u_maze | 0 | drive_escape | -1.000, -0.500, -0.275, -0.045, 0.090, 0.248, 0.388, 0.518, 0.659, 0.810, 1.000 | -1.000, -0.800, -0.533, -0.335, -0.159, 0.009, 0.178, 0.344, 0.535, 0.783, 1.000 |
| u_maze | 0 | mixture_forward | 0.000, 0.062, 0.174, 0.200, 0.308, 0.438, 0.541, 0.628, 0.731, 0.848, 1.000 | -1.000, -0.809, -0.510, -0.303, -0.132, 0.000, 0.156, 0.337, 0.548, 0.853, 1.000 |
| u_maze | 0 | mixture_reverse | -0.999, -0.135, 0.000, 0.149, 0.200, 0.270, 0.415, 0.549, 0.672, 0.812, 1.000 | -1.000, -0.828, -0.509, -0.312, -0.151, 0.000, 0.116, 0.287, 0.495, 0.820, 1.000 |
| u_maze | 0 | mixture_reverse_escape | -0.999, -0.335, 0.000, 0.112, 0.190, 0.227, 0.388, 0.534, 0.658, 0.809, 1.000 | -1.000, -0.942, -0.562, -0.339, -0.166, 0.000, 0.126, 0.301, 0.533, 0.932, 1.000 |
| u_maze | 0 | reflex_drive | 0.000, 0.000, 0.124, 0.175, 0.200, 0.200, 0.351, 0.507, 0.631, 0.790, 1.000 | -1.000, -1.000, -0.545, -0.284, -0.098, 0.000, 0.136, 0.333, 0.622, 1.000, 1.000 |
| u_maze | 1 | drive | -0.999, -0.399, -0.133, 0.054, 0.202, 0.330, 0.450, 0.561, 0.683, 0.814, 1.000 | -1.000, -0.716, -0.502, -0.332, -0.178, -0.031, 0.120, 0.281, 0.461, 0.669, 0.999 |
| u_maze | 1 | drive_escape | -0.999, -0.500, -0.300, -0.041, 0.106, 0.262, 0.401, 0.523, 0.655, 0.798, 1.000 | -1.000, -0.835, -0.584, -0.381, -0.204, -0.032, 0.143, 0.333, 0.545, 0.812, 1.000 |
| u_maze | 1 | mixture_forward | 0.000, 0.051, 0.170, 0.200, 0.306, 0.431, 0.530, 0.615, 0.715, 0.842, 1.000 | -1.000, -0.822, -0.496, -0.291, -0.126, 0.000, 0.144, 0.322, 0.538, 0.863, 1.000 |
| u_maze | 1 | mixture_reverse | -1.000, -0.175, 0.000, 0.141, 0.200, 0.241, 0.402, 0.534, 0.654, 0.799, 1.000 | -1.000, -0.826, -0.524, -0.315, -0.144, 0.000, 0.124, 0.302, 0.499, 0.829, 1.000 |
| u_maze | 1 | mixture_reverse_escape | -1.000, -0.333, 0.000, 0.091, 0.183, 0.200, 0.359, 0.505, 0.634, 0.790, 1.000 | -1.000, -0.949, -0.584, -0.347, -0.157, 0.000, 0.137, 0.332, 0.572, 1.000, 1.000 |
| u_maze | 1 | reflex_drive | 0.000, 0.000, 0.123, 0.175, 0.200, 0.200, 0.354, 0.509, 0.632, 0.788, 1.000 | -1.000, -1.000, -0.594, -0.306, -0.115, 0.000, 0.114, 0.304, 0.599, 1.000, 1.000 |
| medium | 0 | drive | -1.000, -0.401, -0.133, 0.040, 0.185, 0.318, 0.441, 0.563, 0.685, 0.828, 1.000 | -1.000, -0.664, -0.453, -0.281, -0.126, 0.018, 0.165, 0.311, 0.473, 0.674, 0.999 |
| medium | 0 | drive_escape | -1.000, -0.500, -0.258, -0.035, 0.102, 0.256, 0.394, 0.524, 0.662, 0.814, 1.000 | -1.000, -0.791, -0.529, -0.335, -0.159, 0.006, 0.173, 0.334, 0.520, 0.767, 1.000 |
| medium | 0 | mixture_forward | 0.000, 0.099, 0.186, 0.200, 0.309, 0.430, 0.533, 0.624, 0.729, 0.846, 1.000 | -1.000, -0.788, -0.502, -0.299, -0.132, 0.000, 0.145, 0.316, 0.507, 0.771, 1.000 |
| medium | 0 | mixture_reverse | -0.999, -0.135, 0.064, 0.175, 0.200, 0.283, 0.430, 0.559, 0.679, 0.819, 1.000 | -1.000, -0.791, -0.501, -0.305, -0.149, 0.000, 0.122, 0.283, 0.472, 0.755, 1.000 |
| medium | 0 | mixture_reverse_escape | -0.999, -0.314, 0.000, 0.149, 0.200, 0.230, 0.388, 0.530, 0.663, 0.810, 1.000 | -1.000, -0.887, -0.538, -0.323, -0.155, 0.000, 0.118, 0.286, 0.497, 0.809, 1.000 |
| medium | 0 | reflex_drive | 0.000, 0.073, 0.164, 0.200, 0.200, 0.200, 0.379, 0.530, 0.661, 0.809, 1.000 | -1.000, -1.000, -0.567, -0.318, -0.143, 0.000, 0.096, 0.270, 0.485, 0.870, 1.000 |
| medium | 1 | drive | -0.999, -0.399, -0.133, 0.054, 0.202, 0.330, 0.450, 0.561, 0.683, 0.814, 1.000 | -1.000, -0.716, -0.502, -0.332, -0.178, -0.031, 0.120, 0.281, 0.461, 0.669, 0.999 |
| medium | 1 | drive_escape | -0.999, -0.500, -0.290, -0.042, 0.111, 0.264, 0.401, 0.523, 0.655, 0.800, 1.000 | -1.000, -0.817, -0.571, -0.373, -0.199, -0.028, 0.144, 0.325, 0.526, 0.782, 1.000 |
| medium | 1 | mixture_forward | 0.000, 0.106, 0.187, 0.200, 0.310, 0.434, 0.534, 0.624, 0.722, 0.842, 1.000 | -1.000, -0.835, -0.527, -0.328, -0.161, -0.003, 0.110, 0.270, 0.472, 0.750, 1.000 |
| medium | 1 | mixture_reverse | -1.000, -0.175, 0.021, 0.161, 0.200, 0.250, 0.404, 0.531, 0.657, 0.801, 1.000 | -1.000, -0.803, -0.521, -0.320, -0.156, -0.000, 0.105, 0.271, 0.457, 0.728, 1.000 |
| medium | 1 | mixture_reverse_escape | -1.000, -0.321, 0.000, 0.147, 0.200, 0.207, 0.386, 0.527, 0.656, 0.804, 1.000 | -1.000, -0.892, -0.570, -0.349, -0.171, -0.005, 0.125, 0.297, 0.504, 0.816, 1.000 |
| medium | 1 | reflex_drive | 0.000, 0.053, 0.157, 0.196, 0.200, 0.200, 0.352, 0.503, 0.637, 0.788, 1.000 | -1.000, -1.000, -0.547, -0.313, -0.139, 0.000, 0.094, 0.263, 0.480, 0.860, 1.000 |

Every run has zero action-bound violations. The sweep asserts that no renderer was instantiated. Finite-sample mixture shares differ from the requested 0.5 and are identical across the two mazes for each seed because segment selection does not read the scene.

## Interpretation and validation

Every run covers all walkable cells except drive with escape on medium seed 1
(88.46% coverage). Drive with escape also lowers medium occupancy entropy, so
stall reduction alone does not establish better exploration. Reversing mixtures
reduce contact relative to forward-only mixtures. Escape reduces
sustained stalls substantially, while reflex remains the lowest-contact
reference. This does not select a collection policy based on model quality.
The mixture drive share is 51.755% for seed 0 and 50.520% for seed 1.
Every measured escape attempt released on clearance; the hard cap is exercised
by the blocked-ray regression test. Forward-only actions can still produce
brief opposite-heading velocity through native contact dynamics after the
pre-physics velocity projection, so their measured reverse share need not be
zero. The 40-step escape cap bounds the override, not every physical low-speed
run: the sampler may remain stalled after recovery ends.

- `ruff check .`: pass.
- `ruff format --check .`: pass (259 files).
- `mypy`: pass (201 source files).
- Torch-free `pytest -q`: 811 passed, 120 skipped, 48 deselected.
- Torch-free `pytest tests/envs -q`: 224 passed, 76 skipped, 48 deselected.
- Tensor-enabled collection/loader/action-space/planner/session tests:
  74 passed, 26 rendering tests skipped, 8 deselected.
- Regression coverage includes direction-switch rates and occupancy, reflected
  bounds, forward-only behavior, stationary clearance release, full 5–10-step
  backing duration, 40-step cap and retry delay, mixture duration/share
  statistics, manifest bounds for both modes, and CEM/GD projection including
  warm starts. Collection tests stub rendering.

The torch-free Python environment has no torch installed. Its bin directory is
on PATH for subprocess tests. Missing simulator extras and opt-in rendering
checks are skipped; one existing pytest class-fixture deprecation warning
remains. No renderer was created by the measurements.

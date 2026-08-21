# Environment API design

How `jepa_agent.envs` exposes environments to planners, evaluators, and data
collection: one small typed protocol, distribution-shift axes as first-class
API, and batched execution behind a matching vector protocol. Relative to
adajepa's `env/` tree it keeps the same duck-typed surface but types the shift
axes, moves sensor corruption from the evaluator to the env boundary, and
replaces the vendored vectorization with two implementations of one protocol.

## Interface

- `AgentEnv`: a `@runtime_checkable typing.Protocol` in `jepa_agent/envs/core.py`
  with the six existing methods, fully typed:
  `sample_random_init_goal_states(seed)`, `prepare(seed, init_state)`,
  `step_multiple(actions)`, `rollout(seed, init_state, actions)`,
  `eval_state(goal_state, cur_state)`, `update_env(env_info)`.
- Boundary types: numpy arrays in/out at the env boundary; torch stays above it.
- `eval_state` returns a typed `EvalResult(success: bool, metrics: dict[str, float])`
  instead of an ad-hoc dict. Per-env success predicates are science constants:
  each env has a doc under [docs/envs/](../envs/) stating its criterion, pinned
  by a `TestSuccessCriterion` boundary suite in that env's test file.
- `BaseEnvWrapper` (ABC) implements `rollout()` from `prepare` + `step_multiple` and
  centralizes seeding — ported envs inherit it; external implementations (e.g. a
  future robot interface) only need to satisfy the Protocol.

## Distribution-shift axes as first-class API

The four shift axes are the lab's scientific focus; they stop being stringly
`++env_kwargs_override` dicts and become frozen dataclasses:

```python
ShiftSpec(
    shape: ShapeShift | None,      # e.g. PushT block: T/I/L/Z/square/small_tee
    visual: VisualShift | None,    # colors, corruptions
    dynamics: DynamicsShift | None,# density_scale, damping_scale (consumed at MJCF build)
    layout: LayoutShift | None,    # per-episode maze_spec
)
```

- Envs receive it at construction: `make_env(name, shift=...)`.
- Each env declares which axes it supports and raises on unsupported ones.
- Mirrored as hydra structured configs so overrides are typed paths
  (`env.shift.dynamics.density_scale=1.5`).

## Gymnasium integration

- Register under a namespace: `jepa_agent/PushT-v0` via `gymnasium.register`
  (the id exposes the raw sim, e.g. `PushTEnv`).
- Agent-env wrappers COMPOSE their gymnasium-style sim (`.sim`), never inherit
  it: the episode-facing `step` (Feedback semantics) and the sim's 5-tuple
  gym `step` must not share a class. The async vectorizer's worker shim
  adapts the wrapper back to the gymnasium surface, reading the composed
  sim's spaces.
- Mazes run on Gymnasium's `MujocoEnv` with `mujoco>=3.2`; runtime MJCF
  generation uses `mujoco.MjSpec` (dynamics-shift knobs live there).

## Vectorization (as landed)

`jepa_agent/envs/vector.py` defines a `VectorAgentEnv` Protocol (the batched
mirror of `AgentEnv`; leading axis = env index) with two implementations:

- `SyncVectorAgentEnv` — an in-process loop. Used when planning is per-sample
  anyway (adaptive MPC / AdaJEPA): subprocess parallelism buys nothing there,
  and `sub_env(i)` hands out single-env views for the per-sample evaluator
  swap. Entry points pick it automatically for AdaJEPA planners.
- `AsyncVectorAgentEnv` — subprocess workers via
  `gymnasium.vector.AsyncVectorEnv`. gymnasium's `call()` **broadcasts
  identical arguments to every worker**, so each worker wraps its env in an
  index-aware shim that slices the batched seeds/states/actions down to its
  own row. This shim is correctness-critical — without it every worker would
  run env 0's episode — and is guarded by an Async≡Sync equivalence test.

## Sensor-level corruption

Image corruption ("blur", "snp1", "snp5", "dark") is declared on the shift
spec (`ShiftSpec.visual.corruption`) but implemented at the env boundary, not
inside envs or the evaluator: a corrupted camera is a property of the sensor,
identical for every env. `make_env` strips
the corruption field before the env validates its shift axes (an env's
"visual" axis support means renderer colors) and installs an env-agnostic
`CorruptionWrapper`, so planners, the evaluator, test-time adaptation, and any
future data-collection stream all observe the corrupted world uniformly —
including goal images rendered during goal preparation.

## Rendering (single source of truth)

- CI (no GPU): `MUJOCO_GL=osmesa` with apt `libosmesa6-dev`.
- GPU nodes: `MUJOCO_GL=egl`.

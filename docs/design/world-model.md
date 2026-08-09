# World-model architecture

How `jepa_agent` composes JEPA world models, and where to plug in new research
ideas. The guiding rule: **techniques are swappable components selected by
config, not flags threaded through a monolith.** Every extension point below is
"implement one interface + add one yaml".

## Composition

A `WorldModel` (`jepa_agent/models/world_model.py`) is assembled from five
submodules plus three strategy objects:

```
                        ┌────────────────────────────────────────────┐
 obs["visual"] ────────►│ encoder          (b,t,patches,emb)         │
 obs["proprio"] ───────►│ proprio_encoder  (b,t,d_p)   [optional]    │──┐
 actions ──────────────►│ action_encoder   (b,t,d_a)                 │  │
                        └────────────────────────────────────────────┘  │
                                                                        ▼
                conditioner.concat(visual, proprio, act)  ──►  z (b,t,tokens,dim)
                                                                        │
                        ┌───────────────────────────────┐               │
                        │ predictor (causal ViT)        │◄──────────────┘
                        │   z[:, :num_hist] → z_pred    │
                        └───────────────────────────────┘
                                     │
        prediction_loss(z_pred, target.build_targets(...), conditioner)
                   + Σ regularizers  + decoder reconstruction
```

`build_world_model(cfg, action_dim, proprio_dim)`
(`jepa_agent/models/build.py`) derives every dependent quantity (predictor
token count and width, tokenizer input channels) from the config and the raw
data dims. It never takes a dataset object, so the same factory serves
training, planning, and checkpoint loading.

Submodule attribute names (`encoder`, `proprio_encoder`, `action_encoder`,
`predictor`, `decoder`) are a stable contract: checkpoint keys map onto them
directly, and test-time adaptation reaches parameters through them.

## The three strategy interfaces

### Action conditioning — `ActionConditioner`

How action/proprio embeddings enter the latent is geometry, owned by one
object (`jepa_agent/models/conditioning.py`): `concat`, `separate`, `visual`,
`proprio`, `visual_proprio`, `replace_actions`, plus `num_tokens` /
`predictor_dim` so the factory can size the predictor. Two implementations
exist — `TokenConcat` (extra tokens per frame) and `FeatureConcat` (tiled
feature concat) — matching the legacy `concat_dim` 0/1.

*Add a new scheme* (cross-attention, FiLM, ...): subclass `ActionConditioner`,
add `configs/model/conditioning/<name>.yaml`. `WorldModel.forward` does not
change; neither do planners or TTA, which only slice `z` through the interface.

### Prediction targets — `TargetStrategy`

The collapse-relevant decision of whether gradients flow into the target branch
(`jepa_agent/losses/targets.py`): `build_targets(model, obs, act, z) → z_tgt`
plus `post_optim_step(model)`, which the trainer contractually calls after
every optimizer step. `StopGradTarget` and `OnlineTarget` exist; an EMA target
encoder plugs in here later — it gets the raw inputs to re-encode, may register
itself as a module on the model (so it checkpoints), and updates its weights in
the post-step hook. Config: `model/target=stopgrad|online`.

### Anti-collapse regularizers — `Regularizer`

`nn.Module`s mapping a `LossContext(z, z_pred, z_tgt, conditioner, model)` to
`RegularizerOutput(loss, logs)` (`jepa_agent/losses/regularizers.py`). Stored
as an `nn.ModuleDict`, composed N-of-a-group from config:

```yaml
defaults:
  - model/regularizer@model.regularizers.vicreg: vicreg
  - model/regularizer@model.regularizers.curvature: curvature
```

Ablating one is a CLI delete: `'~model/regularizer@model.regularizers.vicreg'`.

**Preserved quirk:** regularizers apply only when a predictor exists
(decoder-only runs are unregularized), mirroring the original training code —
changing this would alter decoder-only baselines.

## Proprio is an ablation, not a fork

`model/proprio_encoder=none` sets `proprio_emb_dim=0`; both conditioners, the
prediction loss, objectives, and the evaluator degrade gracefully (proprio
slices return `None`, proprio loss terms become zero). No code changes needed
to run vision-only ablations.

## Loss structure (parity-critical)

- The prediction MSE lives in one place —
  `jepa_agent/losses/prediction.py:prediction_loss` — shared verbatim by
  training and AdaJEPA test-time adaptation, sliced per modality through the
  conditioner.
- The decoder always decodes **detached** latents: reconstruction never shapes
  the representation.
- `decoder_loss_pred` (decoded predictions vs. ground truth) is **logged but
  never added to the total loss**; only `decoder_loss_reconstructed`
  (+0.25 · VQ commitment) trains the decoder. This mirrors the original
  implementation exactly — do not "fix" it.

## Checkpoints (format v1)

`jepa_agent/checkpoint.py` — `torch.load(weights_only=True)`-safe payloads:
per-component `state_dicts`, the resolved `model` config node as YAML,
`action_dim`/`proprio_dim`, optional per-optimizer states, and free-form
`meta` (epoch, frameskip, wandb run id). `load_world_model(path)` rebuilds via
`build_world_model` from the stored config and loads every component with
`strict=True`. Pickled modules are never written and never loaded.

## Planning and test-time adaptation

The planning stack (`jepa_agent/planning/`) consumes the model only through
`encode_obs` / `rollout` / the conditioner accessors:

- **Planners**: `GDPlanner`, `CEMPlanner`, and `MPCPlanner`, which replans with
  a sub-planner (a config node with a real `_target_`) and executes prefixes in
  the env. Objectives (`last`/`all`/`staged`) and goal sources
  (`dset`/`random_action`/`random_state`/`file`/`segments`) are registries —
  a new one is a function plus a config entry.
- **AdaJEPA** (`planning/adajepa/`): `AdaJEPATrainer` finetunes parameter
  subsets between replans using the shared `prediction_loss`; the subsets come
  from each component's `tta_parameters(last_layer_only)` accessor, so any
  encoder/predictor is adaptable without TTA knowing its internals.
  `AdaJEPAMPCPlanner` plans per sample over `SyncVectorAgentEnv.sub_env(i)`
  views, resetting weights bitwise between samples.
- **Continual-learning seams** (design only, not implemented): when to reset is
  the planner's call site — a future `ResetPolicy` (`per_episode|never|
  on_shift`) slots in without touching TTA internals; cross-episode memory is
  "don't clear the replay buffer".

Visual corruption is **not** an evaluator concern: it is a sensor property,
installed at the env boundary by `make_env` (see
[envs.md](envs.md#sensor-level-corruption)), so planners, the evaluator, and
TTA all see the corrupted world consistently.

## Future env suites: adapters, never vendoring

PushT is the only *vendored* env (its physics is the reproduction artifact).
Third-party gymnasium-compatible suites — **ogbench, metaworld, libero** —
land as thin `BaseEnvWrapper` adapters in `envs/<suite>/wrapper.py`, a
per-suite extra (`envs-ogbench`, ...), and a `register_env` entry. Nothing in
`planning/` or `training/` may import a concrete env; everything goes through
`AgentEnv`/`VectorAgentEnv`. Their offline datasets plug in as `TrajDataset`
subclasses, which assume nothing about storage format.

## wandb conventions

All logging is config-driven through `wandb.*` keys (`entity`, `project`,
`mode`) and `jepa_agent.training.init_wandb` — project names never appear in
code. The default `mode: disabled` returns a no-op logger without importing
wandb, so tests and CI never touch the network. Training logs per-epoch means
of `loss_components` plus open-loop rollout errors; planning logs per-MPC-iter
success rates and `adajepa/pred_loss`. Resume reuses the run id stored in
checkpoint meta.

## Reproducibility notes

- `seed_everything` must run **before** dataset construction:
  `TrajSlicerDataset` permutes its windows with the global numpy RNG at
  construction (hence `DataLoader(shuffle=False)`), and goal sampling uses the
  global `random` module in a fixed call order. Reordering these calls silently
  changes training curricula and evaluation sets.
- `cv2` resize/blur are part of PushT's observation function — never swap them
  for PIL/scikit-image equivalents.

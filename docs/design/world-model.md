# World-model architecture

How `jepa_agent` composes JEPA world models, and where to plug in new research
ideas. The guiding rule: **techniques are swappable components selected by
config.** Every extension point below is "implement one contract + add one
yaml".

## Composition

A `JEPAWorldModel` (`jepa_agent/models/jepa_wm.py`) is three core components,
any number of named heads, and an objective:

```
 obs {visual, proprio} ──► encoder  (VisualProprioEncoder)  ──► z (b, t, p, d)
 actions ──────────────► action_encoder ──► a (b, t, 1, d_a)      │
                                                                  ▼
                         predictor(z[:, :num_hist], a[:, :num_hist]) ──► z_pred (b, num_hist, p, d)
                                                                  │
      heads[name](encoder.split(z))    e.g. decoder -> pixels, agg -> global vector
                                                                  │
      objective(LossContext) = Σ weight_i · term_i   ──► loss, logs
```

Every component satisfies one of the contracts in `jepa_agent/models/base.py`:

| contract | shape contract | concrete |
|---|---|---|
| `Encoder` | `(b, t, ...)` or obs dict → `(b, t, num_tokens, emb_dim)`; `split(z)` → `{Modality: view}` | `VisualProprioEncoder`, `DinoV2Encoder`, `ResNet*`, `DummyEncoder`, `ProprioceptiveEmbedding`, `DummyRepeatActionEncoder` |
| `Predictor` | `(z (b,t,p,d), a (b,t,1,d_a))` → `(b, t, p, d)`, causal; owns `num_hist`/`num_pred` | `ViTPredictor` |
| `Head` | `encoder.split(z)` → one tensor; `trainable` flag | `VQVAEDecoder`, `TransposedConvDecoder` (`Decoder`: → `(b, t, 3, H, W)`), `AvgPoolHead`, `FlattenPoolHead`, `MLPPoolHead` |
| `Loss` | `LossContext` → unweighted scalar; `weight`, optional `head` | `PredMSE`, `ReconMSE`, `Var`, `Covar`, `Curv` |

`build_jepa_wm(cfg, action_dim, proprio_dim)` (`jepa_agent/models/build.py`)
derives every dependent quantity (predictor token count and width, tokenizer
input channels, decoder width) from the config and the raw data dims alone, so
the same factory serves training, planning, and checkpoint loading.

Submodule attribute names (`encoder`, `action_encoder`, `predictor`, `heads`,
`objective`) are a stable contract: checkpoint components map onto them
directly, and test-time adaptation reaches parameters through them.

## One `Encoder` contract, one fusion knob

Visual backbones, the action/proprio vector encoders, and the fused
observation encoder all satisfy `Encoder`. Vector encoders emit one token per
frame, so fusion is plain tensor algebra.

`VisualProprioEncoder` owns the visual backbone and the optional proprio
encoder and fuses them per `Fusion`:

- `BROADCAST` (legacy `concat_dim=1`): proprio is repeated
  `num_proprio_repeat` times, copied onto every visual token, and concatenated
  on the embedding axis — tokens widen.
- `TOKEN` (legacy `concat_dim=0`): proprio becomes one extra token per frame.

`ViTPredictor` fuses the action embedding the same way, in front of the
transformer, and returns only the observation part of every token. The single
`model.fusion` key feeds both, so the latent layout stays one config knob and
`z` itself never carries actions. `encoder.split(z)` returns the per-modality
views (`Modality.VISUAL`, `Modality.PROPRIO`); the `PROPRIO` key is absent
when proprio is ablated (`model/proprio_encoder=none`), and every consumer
degrades gracefully.

*Add a new fusion* (cross-attention, FiLM, ...): a new `Encoder` subclass for
the observation side, a new `Predictor` for the action side.

## Heads: named readouts

Anything read off the latent beyond prediction is a `Head`: it receives
`encoder.split(z)` and returns one tensor. Heads are optional, composed by
name into `model.heads` (`model/head@model.heads.<name>=<option>`),
checkpointed as one `heads` component, and callable at inference through
`wm.head(name, z)` (`wm.decode(z)` is sugar for the `decoder` head).

- `decoder` — pixels for reconstruction training and rollout visualization.
- `agg` — a pooled global feature (`MLPPoolHead` is the straightening paper's
  `agg_type=mlp` head; `AvgPoolHead`/`FlattenPoolHead` the other two), usable
  by a loss term or by a planner cost.

Which heads exist is per model; a loss term that names a missing head fails at
construction, and so does a trainable head that no term reads (its parameters
would never receive a gradient, and DDP's reducer would raise on them). A head
kept for inference only says `trainable: false`.

## The objective: a weighted sum

`Objective` (`jepa_agent/models/objectives/base.py`) runs every configured
`Loss` term on the `LossContext` that `forward` fills (`obs`, `act`, `z`,
`z_pred`, `z_tgt`, the heads, and lazily computed split views) and sums
`weight · value`. Weight 0 logs a term without training on it.

Stop-gradient decisions belong to the term that needs them:

- `PredMSE(target=stop-grad|online)` — the 1-step latent MSE; `stop-grad`
  detaches the target (**the default anti-collapse**, `model/objective=jepa`), `online` is
  the collapse-prone regime (`model.objective.losses.pred_mse.target=online`).
  An EMA target encoder is the planned third mode.
- `ReconMSE(head, source=z|z_pred, detach=True)` — decoder pixel MSE; `detach`
  keeps reconstruction from shaping the representation (today's rule).
  `source=z_pred` at weight 0 is the logged-only decoded-prediction error.
- `Var`, `Covar` — the two VICReg terms on the fused latent.
- `Curv(head=None|agg)` — temporal straightening on visual tokens, or on a
  pooling head's global feature (legacy `aggcos`). The head name must match a
  registered head, checked at construction; `+model/loss=curv_pooled` is the
  one-file recipe that registers the `agg` head and names it in the term, so
  the name is written once.

Terms compose N-of-a-group from config:

```yaml
defaults:
  - /model/loss@model.objective.losses.var: var
  - /model/loss@model.objective.losses.curv: curv
```

Ablating one is a CLI delete: `'~model.objective.losses.var'`. Terms are
`nn.Module`s, so a term that owns parameters (an EMA encoder, an
inverse-dynamics head) checkpoints with the objective and trains in its own
optimizer group.

## Loss structure (parity-critical)

- The prediction MSE lives in one place — `PredMSE`, sharing
  `prediction_mse` with AdaJEPA test-time adaptation — so both optimize the
  identical objective.
- The decoder decodes **detached** latents by default: reconstruction never
  shapes the representation. `pred_recon_mse` (decoded predictions vs. ground
  truth) is **logged but never added to the total loss** (weight 0); only
  `recon_mse` trains the decoder. This mirrors the original implementation —
  do not "fix" it by giving it weight.
- Before `training.decoder_start_epoch` the trainer disables the terms that
  read the decoder, so the step neither decodes nor scores reconstructions.

## Checkpoints (format v2)

`jepa_agent/models/checkpoint.py` — `torch.load(weights_only=True)`-safe payloads:
per-component `state_dicts` (`encoder`, `action_encoder`, `predictor`, `heads`,
`objective`), the resolved `model` config node as YAML, `action_dim`/`proprio_dim`,
optional per-optimizer states, and free-form `meta`. `load_jepa_wm(path)`
rebuilds via `build_jepa_wm` from the stored config and loads every component
with `strict=True`. Format v1 checkpoints (pre-refactor) upgrade on load:
weights are shape-identical, so the loader remaps `encoder.*` →
`encoder.visual.*`, `proprio_encoder.*` → `encoder.proprio.*`, `decoder.*` →
`heads.decoder.*`, the old encoder pooling head → `heads.agg.*`, and rewrites
the config (`conditioning` → `fusion`, `target`/`regularizers` → `objective`).

## Consumers

Planners and agents consume the model only through `encode` / `predict` /
`rollout` / `head` and `encoder.split`. Test-time adaptation selects its
parameter subsets adaptation-side (`select_params` modes in
`agents/adajepa.py`), applied to the visual backbone `encoder.visual`;
components carry no TTA knowledge. Acting and adaptation are designed in
[agents.md](agents.md). Everything env-side is covered in [envs.md](envs.md);
nothing in models/planning/training imports a concrete env.

## wandb conventions

All logging is config-driven through `wandb.*` keys (`entity`, `project`,
`mode`) and `jepa_agent.training.init_wandb`; project names live only in
config. The default `mode: disabled` returns a no-op logger without importing
wandb, so tests and CI run offline. Training logs per-epoch means of the
objective's `logs` (one metric per term, named after the term) plus open-loop
rollout errors; planning logs per-replan success rates (`mpc/success_rate`)
and `adajepa/pred_loss`. Resume reuses the run id stored in checkpoint meta.

## Reproducibility notes

- `seed_everything` must run **before** dataset construction:
  `TrajSlicerDataset` permutes its windows with the global numpy RNG at
  construction (hence `DataLoader(shuffle=False)`), and goal sampling uses the
  global `random` module in a fixed call order. Reordering these calls silently
  changes training curricula and evaluation sets.
- `cv2` resize/blur are part of PushT's observation function — never swap them
  for PIL/scikit-image equivalents.

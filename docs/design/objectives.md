# Objectives

A world model trains on one objective, a weighted sum of loss terms that you
choose in config. Prediction in latent space is the core term. Others add
reconstruction, regularizers against collapse, or temporal straightening.
Because every term is a separate config entry, you can reproduce a paper's
objective, change a weight or ablate a term without touching code.
[world-model.md](world-model.md) explains how the model's components fit
together.

## Weighted sum

Each training step encodes a window of frames, predicts the next latents and
hands everything to the objective. The objective runs every term, multiplies
each value by its weight and adds them up. It logs each term under its own
name next to the total, so W&B shows every term separately.

A term with weight 0 is computed and logged but does not train, which is the
usual way to watch a quantity without optimizing it.

## Shipped terms

The package ships these loss terms.

| name | what it scores |
|---|---|
| `pred_mse` | one-step prediction error in latent space |
| `recon_mse` | a decoder's reconstruction of the observed frames |
| `pred_recon_mse` | the decoded predictions against the frames they predict |
| `var`, `covar` | VICReg's variance and covariance terms on the latents |
| `curv` | temporal straightening, `1 - cos` between successive latent steps |
| `variance_floor` | squared standard-deviation floor, optionally with slow channels |
| `sigreg` | LeJEPA's sketched test that the latents look like an isotropic Gaussian |
| `inverse_dynamics` | action prediction from consecutive online visual latents |

What each term trains under the default objective:

| term | scores | trains |
|---|---|---|
| `pred_mse` | `z_pred` vs `z_tgt` | encoder via the history frames, predictor |
| `recon_mse` | `decoder(z)` vs `obs[visual]` | the decoder only |
| `pred_recon_mse`, weight 0 | `decoder(z_pred)` vs the predicted frames | nothing; logged |
| `var`, `covar` | `z` | encoder |
| `curv` | `heads[agg](z)` or `z[visual]` per token | encoder, plus the `agg` head |
| `sigreg` | `z` against the isotropic Gaussian | encoder |
| `inverse_dynamics` | predicted action vs dataset action | encoder and inverse-dynamics head |

`pred_mse` is the same quantity that AdaJEPA's test-time adaptation minimizes,
so training and adaptation optimize one loss. VICReg needs no invariance term
here, because prediction plays that role. `sigreg` alone enforces zero mean and
unit variance along random directions, so it needs no separate variance term.
With `per_frame: true` it treats each time step as its own population, as LeWM
does.

## Configs

The `model/objective` group picks a whole objective, and the `model/loss` group
holds single terms that you add to one.

- `jepa` is the default. It combines prediction with a detached
  reconstruction.
- `latent` keeps `pred_mse` only. Pair it with
  `model/head@model.heads.decoder=none`, since nothing reads a decoder.
- `lewm` is LeWM's objective, online prediction plus a per-frame `sigreg`.
- `svreg`, `slow_svreg` and `vicreg` use online prediction and a squared
  variance floor. Their recipes appear below.

The default objective looks like this.

```yaml
# model/objective/jepa.yaml (the default): prediction + detached reconstruction
losses:
  pred_mse:
    _target_: jepa_agent.models.objectives.PredMSE
    target: stop-grad   # stop-grad: target side detached | online: both sides train
    weight: 1.0
  recon_mse:
    _target_: jepa_agent.models.objectives.ReconMSE
    head: decoder
    source: z           # z | z_pred: the latent decoded
    modality: visual    # the observed stream the decoded frames are scored against
    detach: true        # true: the decoder trains alone | false: pixels also train the encoder
    weight: 1.0
  pred_recon_mse:
    _target_: jepa_agent.models.objectives.ReconMSE
    head: decoder
    source: z_pred
    modality: visual
    detach: true
    weight: 0.0
```

### Overrides

Append overrides like these to a training command to add a term from the
`model/loss` group, ablate a term by deleting it, or change a weight.

```text
+model/loss@model.objective.losses.var=var
'~model.objective.losses.var'
model.objective.losses.recon_mse.weight=0.5
```

Pooled curvature, the straightening paper's `aggcos`, needs a pooling head as
well as the term. `+model/loss=curv_pooled` adds the `agg` head, its optimizer
group and the link from `curv` to it in one file. Compose it on top of a
config that already has the `curv` term.

### Inverse dynamics

Inverse dynamics predicts the action between consecutive frames from their
online visual latents. The head mean-pools each frame's tokens, concatenates
the two vectors in temporal order, and applies Linear, ReLU, Linear layers.
The loss is MSE against the normalized dataset action block, including all
concatenated actions when using frameskip. Both frames train the encoder,
independently of the prediction term's target mode.

ID is off in every shipped objective. Append this override to a training
command using the default JEPA objective to add it at weight 1.0:

```text
+model/loss=inverse_dynamics
```

For LeWM, append these overrides instead:

```text
model=lewm training=lewm
+model/loss=inverse_dynamics
```

Only `model.predictor.num_pred=1` is supported; other horizons fail during
construction. The recipe declares an `InverseDynamicsHead` under
`model.heads.inverse_dynamics`, with `hidden_dim: 512`. Set
`model.heads.inverse_dynamics.hidden_dim` to change its width. The loss's `head`
selects this head; a missing head or a different head type fails during construction.
Renaming requires changing both the `model.heads` key and the loss's `head`.
A `hidden_dim` on the loss in a YAML or saved config raises an error directing
you to the head; a command-line override of the old key fails in Hydra.

Older checkpoints and exports receive the head declaration when loaded, preserving
their weights and dimensions.

The recipe adds the `training.optimizers.head_inverse_dynamics` group, following
`head` when you rename it. The group inherits the predictor optimizer's class,
learning rate and weight decay, or LeWM's joint `model` group settings.
Unspecified weight decay uses the optimizer default, which is 0.01 for
AdamW in the research implementation. Override this group's settings to tune
the head independently.

## SVReg, Slow SVReg and VICReg

These presets combine online prediction MSE with a squared mean variance floor
at weight λ, default 10. Both prediction sides receive gradients. From the
repository root, with the training dependencies and PointMaze data installed
(see [datasets](datasets.md)), these commands train each objective on U-maze:

```bash
# SVReg
uv run python projects/temporal-straightening/train.py \
  model/encoder=small_resnet model.encoder.dim=128 model/proprio_encoder=none \
  model/objective=svreg model/head@model.heads.decoder=none
# Slow SVReg: single-token visual latent, width divisible by eight
uv run python projects/temporal-straightening/train.py \
  model/encoder=small_resnet model.encoder.dim=128 model/proprio_encoder=none \
  model/objective=slow_svreg model/predictor=vit_gated model/head@model.heads.decoder=none
# VICReg, mean convention
uv run python projects/temporal-straightening/train.py \
  model/encoder=small_resnet model.encoder.dim=128 model/proprio_encoder=none \
  model/objective=vicreg model/head@model.heads.decoder=none
```

Add `env=<env> dataset=<env>` for another task. The paper's per-task settings,
with their encoder, learning rate, weight, action normalization and step budget,
and a shared-recipe comparison measured with `main` are in
[projects/svreg/reproduction.md](../../projects/svreg/reproduction.md).

`variance_floor` computes `mean(relu(threshold - std(values))²)` in float32,
pooling every sample, frame and token in the local batch. Under DDP, both floor
and slow statistics use only the local rank's shard, matching the research
recipe. Unlike SIGReg, they do not all-reduce population statistics.

`per-dim` scores each channel; `sliced` scores random unit Gaussian projections. Defaults are
threshold 1, 128 slices, centered sample standard deviation (`torch-std`,
correction 1), epsilon 0 and seed 20260915.

A CPU generator uses
`slice_seed + optimizer_step` without advancing the global RNG. The trainer
supplies `global_step`, the completed optimizer steps, so a resumed run
continues the sequence; direct model calls default to step 0.
Evaluation holds the step fixed. `sqrt-var` uses `sqrt(sample_variance + epsilon)`;
`torch-std` ignores epsilon. Squared penalty, mean reduction and the samples
population are fixed.

Slow SVReg partitions channels into eight equal blocks and scores the last one.
It adds `slow_weight * E‖b[t+1] - b[t]‖² / (2 tr Var(b) + 1e-6)` inside the
floor term, with sample variance across the batch and frames. Differences stay
within each sequence. Defaults `slow_groups=8`, `slow_blocks=1` and
`slow_weight=0.1` give total slow weight λ × 0.1 = 1 at the default λ = 10. The
paper keeps the total at 1 by setting `slow_weight` to 1/λ. With multiple slow
blocks, the term averages their ratios.

The standalone loss disables slowness
with all three settings zero. Model construction rejects slow channels with
fused proprio or multiple latent tokens. Disabling the proprio encoder keeps
the last block entirely within the visual latent.

The `vit_gated` predictor returns `z + c * f(z, a)`. The residual is the
transformer's pre-normalization output minus its input, cropped to latent
channels. It uses `skip=identity`, `skip_fixed=true`, `skip_gate_init=0.1`;
the copy stays fixed and channel gates learn. The bypassed final norm is frozen.

Constructor defaults `skip=None`, `skip_fixed=False`, `skip_gate_init=0` preserve
existing outputs and checkpoint parameters. Setting `skip_fixed=False` with
an identity skip also trains the copy map. AdaJEPA's `last_block` adaptation
selects the final transformer block and norm; it does not adapt the gate.

VICReg pins `std=torch-std` and `epsilon=0`, and uses `per-dim` plus covariance
at weight 0.4, or 0.04 × λ. When changing
`model.objective.losses.variance_floor.weight`, also set
`model.objective.losses.covar.weight` to 0.04 × λ for VICReg.
The existing `Var` keeps its unsquared hinge and epsilon 1e-4.

The floor defaults (slices, standard deviation, epsilon, seed) match the runs in
`projects/svreg`. The paper's Cube run
used `model.objective.losses.variance_floor.slice_seed=20260909`, and its Reacher
runs used:

```text
model.objective.losses.variance_floor.std=sqrt-var
model.objective.losses.variance_floor.epsilon=0.0001
model.objective.losses.variance_floor.slice_seed=20260908
```

## Gradient flow

Each term compares a latent the model produced against a target, and where
the gradient is cut decides what the term trains. Two settings control it.

### Prediction targets

`target` on `pred_mse` decides whether the target side carries a gradient.
With `stop-grad` the targets are frozen copies of the encoder's latents, while
the predictor still trains and the encoder trains through the history frames.
With `online` both sides train, which can collapse the latents to a constant
unless another term prevents it, such as `var` and `covar` or `sigreg`.

The shipped `jepa` and `latent` objectives use `stop-grad`, and `lewm` uses
`online` with `sigreg`. If you build `pred_mse` without a `target`, it
defaults to `online`. An `ema` target with a slow-moving encoder copy is not
implemented.

### Head inputs

`detach` on a term that reads a head decides whether its loss reaches the
representation. With `detach: true` only the head learns, while with `false` the
loss also trains the encoder, and the predictor too when the term decodes
predictions.

This is separate from `trainable` on the head, which says only whether the
head's own weights train. The default reconstruction trains the decoder on
detached latents, so pixels never shape the representation. A frozen head with
an attached term does the opposite and trains the representation through a
fixed readout.

## Reproduction defaults

Two defaults matter for matching the published numbers. Leave them as they are
unless you mean to change the method.

- `pred_recon_mse` stays at weight 0, as in the original implementation. Giving
  it weight changes the objective.
- `recon_mse` decodes detached latents, so reconstruction trains only the
  decoder.

The `var` and `covar` math is copied from the original codebase, which lets
parity tests pin it.

## Heads and the training schedule

Building the model checks its heads against the loss terms. Each model defines
its own heads, and building fails if a loss term names a head the model does
not have. It also fails if a trainable head is not used by any loss term,
because that head would never get a gradient. Mark a head kept only for
inference with `trainable: false`.

`training.decoder_start_epoch` delays reconstruction. Before that epoch the
trainer switches off every term that reads the decoder, so the step neither
decodes nor scores pixels. The default is 1, which runs those terms from the
start.

A head gets an optimizer group under `training.optimizers`, like any other
module, so the recipe that adds a head also adds its group. The trainer
reports a missing group at startup.

## Adding a term

A new term takes four steps.

1. Subclass `Loss` in a module under `models/objectives/`. Compute the term
   from the tensors the model passes in, and return an unweighted scalar.
2. Describe what the term scores with the shared fields `head`, `source`,
   `modality`, `target` and `detach`. Pass the term's own hyperparameters,
   such as `sigreg`'s slice count, as keyword arguments and declare them in
   `params`.
3. Export the class from `models/objectives/__init__.py` and add a
   `model/loss/<name>.yaml` with a comment on each setting.
4. Pin the math in a test under `tests/models/` (for example,
   `test_inverse_dynamics.py`). Update the shared contract checks in
   `tests/models/test_objective_terms.py`, including its reviewed list of
   allowed hyperparameter names.

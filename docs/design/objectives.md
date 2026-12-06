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
hands everything to the objective.

```python
# Objective.forward in jepa_agent/models/objectives/base.py
logs = {}
total = ctx.z.new_zeros(())
for name, term in self.terms():
    if not term.enabled:
        continue  # switched off by the trainer, as decoder terms are before decoder_start_epoch
    value = term(ctx)  # the term's unweighted scalar
    logs[name] = value
    total = total + term.weight * value
logs["loss"] = total
return logs
```

A term with weight 0 is computed and logged but does not train, which is the
usual way to watch a quantity without optimizing it.

## Shipped terms

The package ships these loss terms. The last column assumes each term's default
settings.

| Term | Scores | Trains |
|---|---|---|
| `pred_mse` | one-step prediction error in latent space | predictor, and encoder through the history frames |
| `recon_mse` | a decoder's reconstruction of the observed frames | the decoder only |
| `pred_recon_mse` | the decoded predictions against the frames they predict | nothing at its default weight 0 |
| `var`, `covar` | VICReg's variance and covariance terms on the latents | encoder |
| `variance_floor` | a squared standard-deviation floor, optionally with slow channels | encoder |
| `curv` | temporal straightening, `1 - cos` between successive latent steps, per token or on the `agg` head | encoder, plus the `agg` head |
| `sigreg` | LeJEPA's sketched test that the latents look like an isotropic Gaussian | encoder |
| `inverse_dynamics` | the action predicted from consecutive visual latents | encoder and the inverse-dynamics head |

`pred_mse` is the same quantity that AdaJEPA's test-time adaptation minimizes,
so training and adaptation optimize one loss. VICReg needs no invariance term
here, because prediction plays that role. `sigreg` alone enforces zero mean and
unit variance along random directions, so it needs no separate variance term.
With `per_frame: true` it treats each time step as its own population, as LeWM
does.

## Configs

The `model/objective` group picks a whole objective, and the `model/loss` group
holds single terms and recipes that you add to one.

- `jepa` is the default. It combines prediction with a detached
  reconstruction.
- `latent` keeps `pred_mse` only. Pair it with
  `model/head@model.heads.decoder=none`, since nothing reads a decoder.
- `lewm` is LeWM's objective, online prediction plus a per-frame `sigreg`.
- `svreg`, `slow_svreg` and `vicreg` use online prediction and a squared
  variance floor, as described [below](#svreg-slow-svreg-and-vicreg).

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
online visual latents. The loss is MSE against the normalized dataset action,
which under frameskip includes every concatenated action. Both frames train the
encoder, whatever the prediction term's target mode.

```text
# sketch of InverseDynamicsHead and InverseDynamicsMSE (models/heads/, models/objectives/)
visual = ctx.z_split[VISUAL]  # online latents, not detached: (b, frames, tokens, width)
pooled = mean of visual over tokens  # (b, frames, width)
predicted = mlp(concat(pooled[:, :-1], pooled[:, 1:]))  # Linear(2 * width, hidden_dim), ReLU, Linear
loss = mse(predicted, ctx.act[:, :frames - 1])  # the action taken at the first frame of each pair
```

No shipped objective includes it. Add it at weight 1.0 with one override, on
the default objective or on LeWM.

```text
+model/loss=inverse_dynamics
model=lewm training=lewm +model/loss=inverse_dynamics
```

It needs `model.predictor.num_pred=1`, and other horizons fail when the model
is built. The recipe declares the head under `model.heads.inverse_dynamics`
with `hidden_dim: 512`, and the optimizer group
`training.optimizers.head_inverse_dynamics`. The group copies the predictor
group's optimizer, learning rate and weight decay, or those of LeWM's joint
`model` group. If that group sets no weight decay, AdamW's default of 0.01
applies. Override the group to tune the head on its own. To rename the head,
change both the `model.heads` key and the loss's `head`.

## SVReg, Slow SVReg and VICReg

These presets combine online prediction MSE, where both sides receive
gradients, with a squared mean variance floor at weight λ, default 10. From the
repository root, with the training dependencies and PointMaze data installed
(see [datasets](datasets.md)), these commands train each objective on U-maze.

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

Add `env=<env> dataset=<env>` for another task.
[projects/svreg/reproduction.md](../../projects/svreg/reproduction.md) gives
the paper's per-task settings and a comparison on a shared recipe.

### Variance floor

`variance_floor` works in float32 over the local batch. Under DDP it uses only
the local rank's shard, as the research recipe does, and it does not all-reduce
like `sigreg`.

```python
# variance_floor in jepa_agent/models/objectives/vicreg.py, without checks and slow channels
x = z.reshape(-1, z.shape[-1])  # one row per sample, frame and token
values = x.float()
if config.form == "sliced":
    directions = _unit_directions(values.shape[-1], num_slices=config.num_slices,
                                  seed=config.slice_seed + int(optimizer_step), device=values.device)
    values = values @ directions  # random unit projections
std = (torch.sqrt(values.var(dim=0) + config.epsilon) if config.std == "sqrt-var"
       else torch.std(values, dim=0))
floor = F.relu(config.threshold - std).square().mean()
```

| Setting | Default | Meaning |
|---|---|---|
| `form` | `per-dim` (`sliced` in SVReg) | `per-dim` scores each channel, `sliced` scores random unit projections |
| `threshold` | 1 | the standard-deviation floor |
| `num_slices` | 128 | projections for `sliced` |
| `std` | `torch-std` | `torch-std` is the centered sample standard deviation and ignores `epsilon`; `sqrt-var` is `sqrt(sample_variance + epsilon)` |
| `epsilon` | 0 | added to the variance under `sqrt-var` |
| `slice_seed` | 20260915 | seed of the projections |

The projections come from a CPU generator seeded with `slice_seed` plus the
completed optimizer steps, so the global RNG is untouched. A resumed run
continues the same sequence, and evaluation holds the step fixed.

### Slow channels

Slow SVReg splits the channels into eight equal blocks and adds a slowness
penalty on the last one, inside the floor term.

```text
slow_weight * E‖b[t+1] - b[t]‖² / (2 tr Var(b) + 1e-6)
```

The variance is taken across the batch and frames. The defaults
`slow_groups=8`, `slow_blocks=1` and `slow_weight=0.1` give a total slow weight
of λ × 0.1 = 1 at the default λ = 10. The paper keeps the total at 1 by setting
`slow_weight` to 1/λ. Slow channels need a single-token visual latent without
fused proprio, so building the model fails with a token grid or with
`model/proprio_encoder=proprio`.

The `vit_gated` predictor adds the transformer's residual to a fixed identity
copy of the latent through learned per-channel gates, which start at 0.1.
AdaJEPA's `last_block` adaptation updates the final transformer block and norm,
not the gates.

### VICReg preset

The VICReg preset uses the `per-dim` floor with `std=torch-std` and
`epsilon=0`, plus `covar` at weight 0.4, which is 0.04 × λ. If you change
`model.objective.losses.variance_floor.weight`, set
`model.objective.losses.covar.weight` to 0.04 × λ as well. The older `var` term
keeps its unsquared hinge and epsilon 1e-4.

The floor defaults match the runs in `projects/svreg`. The paper's Cube run
used `model.objective.losses.variance_floor.slice_seed=20260909`, and its
Reacher runs used these overrides.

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

```python
# PredMSE.forward in jepa_agent/models/objectives/prediction.py, on the fused latent
z_pred, z_tgt = ctx.z_pred, ctx.z_tgt  # z_tgt is z[:, num_pred:], the encoder's latents
if self.target is TargetMode.SG:
    z_tgt = z_tgt.detach()  # stop-grad: no gradient through the target side
return prediction_mse(z_pred, z_tgt)  # F.mse_loss
```

With `stop-grad` the targets are frozen copies of the encoder's latents, while
the predictor still trains and the encoder trains through the history frames.
With `online` both sides train, which can collapse the latents to a constant
unless another term prevents it, such as `var` and `covar` or `sigreg`.

The shipped `jepa` and `latent` objectives use `stop-grad`, and `lewm` uses
`online` with `sigreg`. A `pred_mse` built without a `target` defaults to
`online`. An `ema` target is not implemented.

### Head inputs

`detach` on a term that reads a head decides whether its loss reaches the
representation.

```python
# ReconMSE.forward in jepa_agent/models/objectives/reconstruction.py
z = ctx.z_pred_split if self.source is LatentSource.Z_PRED else ctx.z_split
if self.detach:
    z = {m: v.detach() for m, v in z.items()}  # the gradient stops at the head's input
recon = ctx.heads[self.head](z)
tgt = ctx.obs[self.modality][:, -recon.shape[1] :]
return F.mse_loss(recon, tgt)
```

With `detach: true` only the head learns. With `false` the loss also trains
the encoder, and the predictor too when the term decodes predictions.

This is separate from `trainable` on the head, which says only whether the
head's own weights train. A frozen head with an attached term trains the
representation through a fixed readout.

## Reproduction defaults

Two defaults matter for matching the published numbers. Leave them as they are
unless you mean to change the method.

- `pred_recon_mse` stays at weight 0, as in the original implementation.
- `recon_mse` decodes detached latents, so reconstruction trains only the
  decoder.

The `var` and `covar` math is copied from the original codebase, so parity
tests can pin it.

## Heads and the training schedule

Building the model checks its heads against the loss terms. It fails if a loss
term names a head the model does not have, or if a trainable head is used by no
loss term, because that head would never get a gradient. Mark a head kept only
for inference with `trainable: false`.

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
4. Pin the math in a test under `tests/models/`, and update the shared contract
   checks in `tests/models/test_objective_terms.py`, including its list of
   allowed hyperparameter names.

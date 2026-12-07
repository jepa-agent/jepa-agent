# World-model architecture

A JEPA world model predicts what happens next in a learned latent space
instead of in pixels. jepa-agent builds every world model from parts you choose
in the config, so a new encoder, predictor or loss is a config change. This
page covers how a model is built, trained, loaded, exported and published.

## Model parts

An observation is an image plus, for most envs, a proprioceptive vector. A
world model turns it into a prediction with four parts.

1. The **encoder** maps each frame to a grid of latent tokens.
2. The **predictor** takes the latents and actions of the last few frames and
   predicts the latents one step ahead.
3. Optional **heads** read an output off a latent, such as pixels or a pooled
   feature for a planning cost.
4. The **objective** sums the weighted loss terms.

```python
# JEPAWorldModel.forward in jepa_agent/models/jepa_wm.py, one training step
z = self.encode(obs)  # 1. latents of every frame in the window
z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])  # 2. one step ahead
ctx = LossContext(
    optimizer_step=optimizer_step,
    obs=obs,
    act=act,
    z=z,
    z_pred=z_pred,
    z_tgt=z[:, self.num_pred :],  # the frames the predictions target
    heads=dict(self.heads.items()),  # 3. heads, which the loss terms read through
    split=self.encoder.split,
)
logs = self.objective(ctx)  # 4. the weighted total as logs["loss"], and every term
```

Each part is a config group under `model/`. This run picks a pooled DINOv2
encoder.

```bash
uv run python projects/temporal-straightening/train.py --config-name=straighten model/encoder=dino_global
```

| Group | Options | Default |
|---|---|---|
| `model/encoder` | `dino`, `dino_cls`, `dino_global`, `dino_channel`, `dino_2view`, `dino_2view_pool2`, `resnet18`, `resnet_spatial`, `small_resnet`, `small_resnet_gem`, `vit_tiny` | `dino` |
| `model/predictor` | `vit`, `vit_gated`, `adaln` | `vit` |
| `model/action_encoder` | `proprio`, `action_embedder` | `proprio` |
| `model/proprio_encoder` | `proprio`, `none` | `proprio` |
| `model/head` | `vqvae`, `transposed_conv`, `avg_pool`, `flatten_pool`, `mlp_pool`, `none` | `vqvae` as the decoder |
| `model/objective` | `jepa`, `latent`, `lewm`, `svreg`, `slow_svreg`, `vicreg` | `jepa` |

The defaults come from `model=jepa_wm`. `model=lewm` is LeWM, with the
`vit_tiny` encoder and the `adaln` predictor, trained with `training=lewm`.
`model=jepa_wm_2view` is the two-camera model below.

### Encoders

The DINOv2 encoders run the frozen backbone that DINO-WM uses. `dino` reads its
patch grid and `dino_cls` its CLS token, while `dino_global` and `dino_channel`
add a trained projector. `resnet18` starts from ImageNet weights, and the other
ResNet encoders and `vit_tiny` train from scratch.

`small_resnet` flattens its final 7x7 map, so it needs 224-pixel inputs. Set
`model.encoder.pool=avg` to average the map over space, which works at any
input size.

### Camera views

`dino_2view` runs two camera views through one DINOv2 and concatenates their
tokens, 392 per frame at 224 px. The frames carry the views on the channel
axis. `dino_2view_pool2` average-pools each view's grid 2x2 first, which leaves
98 tokens.

`model=jepa_wm_2view` is the default model with `dino_2view_pool2`, no decoder,
no proprio and the `latent` objective. Add `model/encoder=dino_2view` for the
unpooled views, or `model/proprio_encoder=proprio` for proprio. `model=jepa_wm
model/encoder=dino_2view_pool2` keeps the default decoder, which decodes each
view on its own.

A pixel decoder needs one square token grid per RGB view, all of one size, and
building the model fails otherwise. `transposed_conv` decodes only a single
token per frame, and a depth view cannot be decoded.

## Proprio and action fusion

`model.fusion` sets both how the encoder joins the proprio vector to the image
tokens and how the predictor joins the action to the latents. `broadcast`, the
default, copies the vector onto every image token, and `token` adds it as one
extra token per frame.

```text
# per-frame shapes for p image tokens of width d (ConcatEncoder, ViTPredictor.fuse)
model.fusion   encoder latent z      predictor input (z with the action)
broadcast      (p, d + d_proprio)    (p, d + d_proprio + d_action)
token          (p + 1, d)            (p + 2, d)
# the predictor returns the shape of z: it drops the action's part of its output
```

To train without proprio, set `model/proprio_encoder=none`.

## Heads

A head is a small network that reads one output from the latent, added or
removed by name.

```text
model/head@model.heads.decoder=none model/objective=latent   # no decoder
+model/head@model.heads.agg=mlp_pool                           # add a pooled feature
```

The `decoder` head turns latents back into pixels, for reconstruction training
and for visualizing rollouts. The `agg` head pools the latent into one vector
for a loss term or a planning cost. `mlp_pool` is the head from the
temporal-straightening paper.

By default the decoder learns on detached latents, so reconstruction does not
change what the encoder learns. Mark a head you only want at inference
`trainable: false`, because building the model fails if no loss term reads a
trainable head.

### Decoder fitting

To fit a decoder to a finished checkpoint, the probe freezes the model and
trains a decoder head on the encoder's latents. The temporal-straightening and
TD-MPC2 projects each have an entry point.

```bash
# ckpt_path must be absolute: the job runs in its own output directory
uv run python projects/temporal-straightening/train_decoder.py \
    ckpt_path=<run>/checkpoints/model_latest.pt env=<name> dataset=<name>
```

Training the decoder on the model's own predictions is off by default,
because a decoder trained on them hides prediction error.

## Objective

The objective is a weighted sum of loss terms composed in the config. The main
term predicts the next latent with a stop-gradient target, and others
reconstruct pixels, prevent collapse or straighten latent trajectories.
[objectives.md](objectives.md) explains each term and the defaults that
reproduce the papers.

## Checkpoints and loading

A training checkpoint holds each part's weights, the resolved model config, the
data dimensions and the training split's normalization statistics
(`ckpt.norm_stats`). Loading rebuilds the model from the stored config, so you
don't need the original command line, and planning normalizes with the stored
statistics.

```python
from jepa_agent.models.checkpoint import load_model

wm, ckpt = load_model("path/to/model_latest.pt")
z = wm.rollout(obs_0, actions)  # seed latents, then one prediction per later action
frames = wm.decode(z)  # pixels, if the model has a decoder head
```

`load_model` takes a checkpoint file, an export directory or a published model
`hf://<org>/<name>@<rev>`.

```python
# load_model and rebuild_model in jepa_agent/models/checkpoint.py, trimmed
local = resolve_model_path(path)  # an hf:// reference becomes its downloaded snapshot
if is_export_dir(local):
    verify_model_export(local, str(path), require_digests=is_hub_path(path))
    ckpt = load_export(local)
else:
    ckpt = load_checkpoint(local)  # upgrades an older checkpoint format first
model = MODEL_KINDS[ckpt.kind].build(ckpt.config, ckpt.action_dim, ckpt.proprio_dim)
for name, state_dict in ckpt.state_dicts.items():
    load_component_state(getattr(model, name), state_dict)  # strict, one component at a time
return model.to(device), ckpt
```

## Exported weights

An export is the shareable form of a finished run, the weights as
`model.safetensors` and a `config.json` with the model config, the data
dimensions and the run's provenance. It has no optimizer state, so training
cannot resume from it.

With `training.export_weights=true`, the trainer writes an export to `export/`
at the end of a successful run. You can also export any JEPA world-model
checkpoint, though not a TD-MPC2 one, as a job.

```bash
bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>
```

## Model publishing

Publishing is a separate step that never runs automatically.

```bash
ja model push <out_dir> --name <name> --license <license>
ja model fetch <name>[@<rev>]
```

`push` uploads an export and a generated model card to the model repo
`agentic-learning-ai-lab/jepa-agent-<name>`, which is private unless you pass
`--public`. By convention the name is `<env>-<encoder>-<arm>`, and the license
must be a Hub license id such as `mit` or `cc-by-4.0`.
[Hub models](../cli.md#hub-models) lists every option.

A bench spec can name a published model in `checkpoint.path`, and the run then
records the exact commit it used.

## Planners and other consumers

The GD and CEM planners work with any model family that can encode, predict and
roll out. MPPI also needs a reward estimate, a value estimate, a policy prior
and the action bound, which only TD-MPC2 models provide.

```text
# sketch of GDPlanner.plan and CEMPlanner.plan in jepa_agent/planning/planners/
z_goal = wm.encoder.split(wm.encode(goal_obs))  # once per replan
z_0 = wm.encode(current_obs)                    # once per replan
repeat opt_steps times:
    candidates = the plan itself (GD) | num_samples draws from N(mu, sigma) per episode (CEM)
    z = wm.encoder.split(wm.rollout_from_z(z=z_0, act=candidates))
    cost = objective_fn(z, z_goal, step=replan_idx)  # objective=last|all|staged, one per candidate
    GD: one optimizer step on the plan, through the frozen model
    CEM: mu, sigma = mean and std of the topk cheapest candidates
return the plan (GD) | mu (CEM)
```

[agents.md](agents.md) describes acting and test-time adaptation.

## Training budget

Training stops at whichever of `training.epochs` and `training.max_steps`
comes first.

| Key | Default | Effect |
|---|---|---|
| `training.epochs` | 20 (10 with `training=lewm`) | total epochs, including those before a resume |
| `training.max_steps` | `null` | cap on optimizer steps across all epochs |
| `training.validate_every_x_epoch` | 1 | epoch-end validation every n epochs; 0 skips it |
| `training.save_every_x_iterations` | 0 (off) | also save `checkpoints/model_step<step>.pt` every n steps |
| `training.log_every_x_iterations` | 1000 | log running means every n steps; 0 logs per epoch only |
| `training.lr_schedule.final_fraction` | 0 | factor the warmup-cosine schedule ends at, in [0, 1] |

Epoch-end saves go to `checkpoints/model_<epoch>.pt`, and every save also
updates `model_latest.pt`. A step budget can stop training mid-epoch. The trainer
then still logs the epoch and saves `model_latest.pt`, and it validates if
`validate_every_x_epoch` selects that epoch.

```text
# sketch of Trainer.run and Trainer.train_epoch in jepa_agent/training/train_jepa_wm.py
for epoch in range(start_epoch, epochs + 1):  # a resumed run continues its partial epoch
    if max_steps is not None and global_step >= max_steps: break
    for batch in the epoch's remaining batches:
        one optimizer step; global_step += 1
        if max_steps is not None and global_step >= max_steps: break  # mid-epoch stop
    validate every validate_every_x_epoch epochs; log the epoch
    if epoch % save_every_x_epoch == 0: save model_<epoch>.pt and model_latest.pt
if max_steps is not None and steps ran since the last save: save both again
export to export/ if training.export_weights
```

The optional warmup-cosine schedule, `training.lr_schedule`, scales every
optimizer group's learning rate at each step.

```text
# sketch of _init_lr_schedule and warmup_cosine_factor in jepa_agent/training/train_jepa_wm.py
horizon = epochs * batches_per_epoch
if max_steps is not None:
    horizon = min(horizon, max_steps)
warmup = max(1, int(warmup_fraction * horizon))
# at each optimizer step: lr = base_lr * factor, with counter the step across epochs
if counter < warmup:
    factor = counter / warmup
else:
    cosine = 0.5 * (1 + cos(pi * (counter - warmup) / max(horizon - warmup, 1)))
    factor = final_fraction + (1 - final_fraction) * cosine
```

### Data order

By default every epoch reads the training windows in one order, shuffled once
when the dataset is built. The last batch keeps whatever windows remain, and
distributed loading may pad it with repeated windows.

- `training.drop_last=true` drops the incomplete last batch.
- `training.reshuffle_each_epoch=true` draws a fresh order each epoch and needs
  `drop_last=true`. The order's seed is `training.seed` plus
  `training.reshuffle_seed_offset`, which defaults to 9999.
- `dataset.window_stride=k` starts a window at every k-th stored step. For a
  collection that stores every raw env step, set k to the model frameskip so
  windows start only at frames the agent observed. The DM Control dataset
  configs declare it, and the OGBench, ManiSkill, Meta-World and Isaac Lab rope
  loaders take `+dataset.window_stride=k`.

### Resume

A resumed run rebuilds its window order and continues at the next batch,
toward the same total. Resume with the settings the run started with. A changed
`drop_last`, `reshuffle_each_epoch`, `window_stride` or schedule horizon stops
with an error, and with a schedule, changing `epochs` or `max_steps` changes
the horizon.

Checkpoints do not restore random number generator state, so a resumed run can
differ from an uninterrupted one.

### BatchNorm recalibration

Models with BatchNorm layers, such as `vit_tiny`, `adaln`, `small_resnet` and
`resnet_spatial`, plan in eval mode with the saved running statistics, which
can lag behind fast-changing weights. Set `training.bn_recalibrate_batches=N`
(default 0, off) to re-estimate them before each checkpoint write. It averages
over up to N training batches without gradients, for the trainable BatchNorm
layers of the encoder and predictor, and costs up to N forward passes per save.

The validation loss logged each epoch is measured before recalibration, so it
does not match the saved checkpoint exactly.

## W&B logging

The `wandb.*` config keys `entity`, `project`, `name` and `mode` set logging.
The default `mode: disabled` logs nothing and does not import wandb.

Training logs one metric per loss term, averaged per epoch, plus open-loop
rollout errors. Planning logs the success rate after each replan
(`mpc/success_rate`) and `adajepa/pred_loss`. A resumed run continues the
same wandb run.

## Reproducibility notes

Two details silently change results.

- Call `seed_everything` before you build a dataset. Dataset shuffling uses the
  global numpy RNG and goal sampling the global `random` module, so a different
  build order changes the training curriculum and the evaluation set.
- PushT resizes its frames with `cv2`, and the `blur` corruption uses `cv2`
  too. Swapping either for PIL or scikit-image changes the inputs the models
  were trained on.

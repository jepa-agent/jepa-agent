# World-model architecture

A JEPA world model learns to predict what happens next in a learned latent
space instead of in pixels. jepa-agent builds every world model from a few
parts that you choose in the config, so trying a new encoder, predictor or
loss means changing one config option and not the training code. This page is
for anyone who trains, loads, exports or publishes a world model.

## Model parts

An observation is an image plus, for most envs, a proprioceptive vector such as
the agent's position. A world model turns it into a prediction in four steps.

1. The **encoder** maps each frame to a grid of latent tokens.
2. The **predictor** takes the latents of the last few frames and the actions
   taken from them, and predicts the latents one step ahead.
3. Optional **heads** read something useful off a latent, such as pixels for
   visualization or a pooled feature for a planning cost.
4. The **objective** compares predictions with targets and sums the weighted
   loss terms.

Each part is a config group under `model/`. You pick an option per group on the
command line, as in this temporal-straightening run with a pooled DINOv2
encoder.

```bash
uv run python projects/temporal-straightening/train.py --config-name=straighten model/encoder=dino_global
```

| Group | Options |
|---|---|
| `model/encoder` | `dino`, `dino_cls`, `dino_global`, `dino_channel`, `dino_2view`, `dino_2view_pool2`, `resnet18`, `resnet_spatial`, `small_resnet`, `small_resnet_gem`, `vit_tiny` |
| `model/predictor` | `vit`, `adaln` |
| `model/action_encoder` | `proprio`, `action_embedder` |
| `model/proprio_encoder` | `proprio`, `none` |
| `model/head` | `vqvae`, `transposed_conv`, `avg_pool`, `flatten_pool`, `mlp_pool`, `none` |
| `model/objective` | `jepa`, `latent`, `lewm` |

The DINOv2 encoders are the frozen backbone used by DINO-WM, read as a patch
grid, a CLS token or a projected feature. Two encoders compose with any of
them. `ConcatEncoder` runs the named parts of an input through their encoders and
concatenates the tokens (see the next section). With `channels`, its parts are
slices of one frame's channel axis, such as two camera views, and one shared
encoder can run them all. `GridPool` average-pools an encoder's square token
grid. `dino_2view` is two views through one DINOv2 (392 tokens at 224 px), and
`dino_2view_pool2` pools each view 2x2 first (98 tokens).

A pixel decoder on these encoders decodes each view's token grid by itself and
stacks the frames on the channel axis in view order, as the views stack in the
observation (`ViewsDecoder`, wrapped around the decoder at build time).
`model=jepa_wm_2view` is the default model with the pooled two-view encoder, no
decoder, no proprio and the `latent` objective, as in the ManiSkill side + wrist
runs (add `model/encoder=dino_2view` for the unpooled views, or
`model/proprio_encoder=proprio` for proprio). `model=jepa_wm
model/encoder=dino_2view_pool2` keeps the default decoder.

The factory refuses at build time, not at the first training step, a model whose
decoder cannot read the visual tokens:

- a single-token decoder (`transposed_conv`) on a token grid,
- a pixel decoder on tokens that are not square grids of one size, one per view,
- a pixel decoder on views that are not RGB, 3 channels each (a depth view, say),
- a pixel decoder on views fused on the embedding axis (`fusion: broadcast`), where
  every token carries all views.

The visual encoder receives the frames as one tensor, so a `ConcatEncoder` there
needs `channels`. One whose parts are the keys of a dict is refused.

`resnet18` starts from ImageNet weights, and the other ResNet encoders and the ViT
train from scratch. The `vit_tiny` encoder and the `adaln` predictor are LeWM's, and
`model=lewm` selects the whole LeWM model, which you train with
`training=lewm`. The defaults in `model/jepa_wm.yaml` are a `dino` encoder, a
`vit` predictor and a `vqvae` decoder head. `small_resnet` flattens its final
7x7 map and so needs 224-pixel inputs; `model.encoder.pool=avg` averages the
map over space instead and works at any input size.

## Proprio and action fusion

The model has to combine the image tokens with the proprio vector, and the
predictor has to combine them with the action. One setting, `model.fusion`,
chooses how both are done, so the latent layout stays consistent between the
encoder and the predictor.

- `broadcast` copies the vector onto every image token, which makes each token
  wider. This is the default.
- `token` adds the vector as one extra token per frame.

The observation side is a `ConcatEncoder` with two parts, `visual` (the
`model/encoder` choice) and `proprio`. Its parts are attributes of those names, such
as `encoder.visual`, and `encoder.split(z)` returns one latent per modality for the
heads, losses and planners.

The latent itself never contains the action. To train without proprio, set
`model/proprio_encoder=none`. Everything downstream still works without it. A
different kind of fusion, such as cross-attention, is a new encoder for the
observation side and a new predictor for the action side.

## Heads

A head is a small network that reads one output from the latent. Heads are
optional, and you add or remove them by name.

```bash
model/head@model.heads.decoder=none model/objective=latent   # no decoder
+model/head@model.heads.agg=mlp_pool                           # add a pooled feature
```

The `decoder` head turns latents back into pixels. It is used for
reconstruction training and to visualize rollouts. The `agg` head pools the
latent into one vector, which a loss term or a planning cost can use.
`mlp_pool` is the head from the temporal-straightening paper.

Training a head and training the representation through it are separate
choices. By default the decoder learns on detached latents, so reconstruction
improves the decoder without changing what the encoder learns. A head you only
want at inference is marked `trainable: false`. Each trainable head must be
read by some loss term, or the model refuses to build.

### Decoder fitting

You can fit a decoder after training on any checkpoint with
`training/train_decoder.py` (root config `train_decoder`). It freezes the model
and trains a decoder head on the encoder's latents. It can also train on the
model's own predictions, but that is off by default, because a decoder trained
on predictions hides prediction error.

## Objective

The objective is a weighted sum of loss terms that you compose in the config.
The main term predicts the next latent and blocks gradients through the target
side. Other terms reconstruct pixels, keep the latents from collapsing or make
latent trajectories straighter. Setting a term's weight to 0 logs it without
training on it, and deleting it on the command line ablates it.

[objectives.md](objectives.md) explains each term, the gradient settings and
the defaults you need to reproduce the papers.

## Checkpoints and loading

Training writes checkpoints that hold each part's weights, the resolved model
config, the data dimensions and the normalization statistics of the training
split (`ckpt.norm_stats`, see `docs/design/datasets.md`). Loading rebuilds the
model from that stored config, so you do not need the original command line,
and planning scales its data with the stored statistics. Older checkpoints from
before the current layout load and upgrade automatically.

```python
from jepa_agent.models.checkpoint import load_model

wm, ckpt = load_model("path/to/model_latest.pt")
z = wm.rollout(obs_0, actions)  # seed latents, then one prediction per later action
frames = wm.decode(z)  # pixels, if the model has a decoder head
```

`load_model` takes a checkpoint file, an export directory or a published model
`hf://<org>/<name>@<rev>`. It returns the model and the checkpoint record.

## Exported weights

An export is the shareable form of a finished run. It holds the weights as
`model.safetensors` and a `config.json` with the model config, the data
dimensions and the run's provenance, such as the checkpoint hash, env, epoch,
git commit and dataset. It carries no optimizer state, so you cannot resume
training from it.

With `training.export_weights=true`, the trainer writes an export to `export/`
next to `checkpoints/model_latest.pt` at the end of a successful run. You can
also export a JEPA world-model checkpoint yourself. TD-MPC2 checkpoints are not
exported. Export loads and rebuilds the model, so on a
cluster you run it as a job.

```bash
bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>
```

The same checkpoint always gives byte-identical exports. Loading an export
checks its files against the hashes in `config.json`.

## Model publishing

Publishing is a separate step that never runs automatically.

```bash
ja model export <checkpoint> <out_dir>
ja model push <out_dir> --name <name> --license <spdx>
ja model fetch <name>[@<rev>]
```

`push` uploads to the private model repo
`agentic-learning-ai-lab/jepa-agent-<name>`, where the name follows
`<env>-<encoder>-<arm>`. The license is required and must be a Hub license id
such as `mit` or `cc-by-4.0`. The repo gets the weights, a cleaned
`config.json` and a generated model card. A model with a DINO encoder credits
DINOv2 (Apache-2.0, Meta).

The push refuses any value that looks like a local path, so nothing published
reveals your filesystem. A local dataset is published under its folder name
alone. To quote benchmark results in the card, pass a
`ja bench table --format json` output with `--results`. The card quotes it only
if it was computed from this exact model.

A published model loads by reference with
`load_jepa_wm("hf://<org>/<name>@<rev>")`, verified like a fetch. A bench spec
can name one in `checkpoint.path`, and the run then records the exact commit
it used.

## Planners and other consumers

Planners use a world model to imagine the outcome of candidate action
sequences. Gradient-descent and CEM planners encode the current and goal
frames, roll out candidates and score the predicted latents against the goal.
Any model family that can encode, predict and roll out works with them.

MPPI needs more, namely a reward estimate, a value estimate, a policy prior and
the action bound. Today only the TD-MPC2 family provides these. Its value heads
are part of the TD-MPC2 model and not ordinary heads, because they depend on
the action and the goal and are trained by the TD objective. The
[roadmap](../roadmap.md) tracks what changes when a second value-based family
arrives.

Test-time adaptation chooses which parameters to update on the agent side and
adapts the visual backbone. [agents.md](agents.md) describes acting and
adaptation, and [envs.md](envs.md) describes the environments. The model code
never imports a concrete env.

## Training budget

`training.epochs` sets the total epoch limit, including epochs completed before
resume. `training.max_steps` optionally caps the total optimizer steps across
all epochs. It defaults to `null`, which keeps epoch-based training unchanged.
Set it to a positive integer, for example `training.max_steps=50000`.
Training stops at whichever limit comes first. One step updates all active
optimizer groups; the decoder group still follows `training.decoder_start_epoch`.

A step budget can end training partway through an epoch. The trainer then runs
the epoch-end validation (when `validate_every_x_epoch` selects that epoch) and
rollout plots, logs the epoch metrics, and saves the final weights to `checkpoints/model_latest.pt`, even when export is disabled.
Validation also runs after each completed epoch, or every n epochs with
`training.validate_every_x_epoch=n` (0 skips the epoch-end validation; the
mid-epoch validation probe still runs). The optional warmup-cosine
schedule uses the smaller of the step budget and epochs × batches per epoch
as its horizon, including when computing the warmup length; its optional
`final_fraction` (default `0`, must lie in `[0, 1]`) sets the factor the
cosine decays to at the horizon. Checkpoints record the schedule and
horizon (`None` without one), and resuming with a different schedule or
horizon raises an error; older checkpoints without the key resume as
before.

By default every epoch reads the training windows in the order the dataset
shuffled them once at build time. In a single-process run the last batch keeps
whatever windows remain; distributed loading may pad batches with repeated
windows under accelerate. Set `training.drop_last=true` to drop that
incomplete last batch instead; a checkpoint records the setting and resumes
only with the same one. Set `training.reshuffle_each_epoch=true` to draw a
fresh permutation each epoch; it always drops the incomplete last batch, so
it must be set together with `training.drop_last=true`. This option
requires a sized map-style dataset. The permutation's seed is
`training.seed + training.reshuffle_seed_offset` (default offset 9999), and
epoch *e* uses the *e*-th permutation of that generator.

A resumed run rebuilds the same order and continues it at the next batch.
Batches per epoch become the number of full batches, which also sets the
schedule horizon and the resume position, so resume a run with the setting it
started with. With several processes each global batch holds the same windows
as in a single-process run.

The trajectory slicer starts a window at every stored step by default.
`dataset.window_stride=k` keeps every k-th start. The DM Control loader declares
it; the shared collection loader (OGBench, ManiSkill, Meta-World, Isaac Lab rope)
accepts it as `+dataset.window_stride=k`, since those configs do not declare it. When a
collection stores every raw env step and the model frameskip is k, stride k
starts windows only at the frames the agent observed. Checkpoints record the
stride, and a resume with a different stride stops with an error, because the
saved position refers to a different set of windows.

Checkpoints record completed steps and the position within the epoch, with or
without a step budget. `save_every_x_iterations` and `log_every_x_iterations`
count completed steps across epochs. Step saves (`save_every_x_iterations`) go to
`checkpoints/model_step<step>.pt` and epoch-end saves to `checkpoints/model_<epoch>.pt`;
both also update `model_latest.pt`. Resume with the same budget and data layout
to continue toward the same total, skipping batches already processed. Older
checkpoints without step progress retain the completed-epoch interpretation. Checkpoints do not restore random
number generator state, so resumed stochastic operations can differ from an
uninterrupted run.

### BatchNorm running-statistics recalibration

Models with BatchNorm layers (such as `vit_tiny`'s projector, `adaln`'s `pred_proj`,
`small_resnet`, `resnet_spatial`, or `ChannelProjector` with `norm_type: batch`) are
planned in eval mode, which uses the saved running mean and variance. Because EMA
running statistics can lag behind rapidly changing weights, set
`training.bn_recalibrate_batches=N` (default `0`, off) to re-estimate the running
statistics of every trainable BatchNorm layer that the encoder and predictor forward
reaches, by cumulative averaging (`momentum=None`) over up to `N` no-grad training
batches before each checkpoint write (head BatchNorm layers keep their saved
statistics), with non-BatchNorm layers (dropout, frozen modules) held in eval mode
and parameters, RNG state, and data order left unchanged. The extra cost is up to
`N` forward passes of the encoder and predictor per checkpoint save (a no-op when
the model has no trainable BatchNorm layers). The validation loss logged each epoch
is measured before recalibration, so it does not match the saved checkpoint exactly.

## W&B logging

Logging is set by the `wandb.*` config keys `entity`, `project` and `mode`, and
project names live only in config. The default `mode: disabled` logs nothing
and does not import wandb, so tests and CI run offline.

Training logs one metric per loss term, averaged per epoch, plus open-loop
rollout errors. Planning logs the success rate after each replan
(`mpc/success_rate`) and `adajepa/pred_loss`. A resumed run continues the
same wandb run.

## Reproducibility notes

Two details silently change results.

- Call `seed_everything` before you build a dataset. The dataset shuffles
  its training windows with the global numpy RNG when it is built, and goal
  sampling uses the global `random` module. Building them in a different order
  silently changes the training curriculum and the evaluation set.
- `cv2` resize and blur are part of PushT's observation function. Swapping
  them for PIL or scikit-image changes the inputs the models were trained on.

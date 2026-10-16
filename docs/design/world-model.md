# World-model architecture

A world model in `jepa_agent` is built from **swappable components selected by
config**. This page describes how the components fit together and where a new
research idea plugs in. Each extension point needs one implementation of a
contract and one yaml file.

## Composition

A `JEPAWorldModel` (`jepa_agent/models/jepa_wm.py`) has three core components,
any number of named heads and an objective.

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

Shapes are `(batch, time, tokens, width)` throughout. Some design axes are
deliberately left open, such as carried predictor state, compressed context
and hook-based logging. [../tbd.md](../tbd.md) records them.

### Contracts

The contracts live in `jepa_agent/models/base.py` and
`jepa_agent/models/objectives/base.py`. The blocks below list them, the
concrete components that implement them, and the model and objective that
compose them.

```python
# models/base.py
class Modality(StrEnum):  VISUAL = "visual"; PROPRIO = "proprio"; ACTION = "action"
class Fusion(StrEnum):    BROADCAST = "broadcast"; TOKEN = "token"

class Encoder(nn.Module, ABC):
    emb_dim: int; num_tokens: int
    modalities: tuple[Modality, ...]                  # the streams split() returns, in z order
    @abstractmethod
    def forward(self, x) -> Tensor                    # (b, t, ...) or obs dict -> (b, t, num_tokens, emb_dim)
    def split(self, z) -> dict[Modality, Tensor]      # default {modalities[0]: z}; fused encoders undo their fusion

class Predictor(nn.Module, ABC):
    num_hist: int; num_pred: int
    @abstractmethod
    def forward(self, z: (b, t, p, d), a: (b, t, p_a, d_a)) -> (b, t, p, d)   # causal, one step ahead

class Head(nn.Module, ABC):                           # a named readout over the latent
    trainable: bool = True
    @abstractmethod
    def forward(self, z: dict[Modality, Tensor]) -> Tensor                    # receives encoder.split(z)

class Decoder(Head):                                  # forward -> (b, t, 3, H, W)

class WorldModel(nn.Module):                          # what every model family shares: the consumer surface
    encoder: Encoder; action_encoder: Encoder; predictor: Predictor
    heads: nn.ModuleDict[str, Head]; num_hist: int; num_pred: int             # the predictor's window
    def encode(self, obs) -> z                        # encoder(obs): (b, t, p, d)
    def predict(self, z, act) -> z_next               # predictor(z, action_encoder(act))
    def rollout(self, obs_0, act) -> z                # n seed frames, n+T actions -> (b, n+T+1, p, d)
    def rollout_from_z(self, z, act) -> z             # same, from already-encoded seeds; rollout wraps it
    def head(self, name, z) -> Tensor                 # heads[name](encoder.split(z))
    def decode(self, z) -> Tensor                     # head("decoder", z)
```

```python
# concrete
VisualProprioEncoder(*, visual: Encoder, proprio: Encoder | None, fusion: Fusion, num_proprio_repeat=1)
DinoV2Encoder(name, feature_key, image_size)               # frozen DINO-WM backbone: patch grid or CLS token
ProjectedDinoV2Encoder(name, projector, image_size)        # + ChannelProjector | GlobalProjector (dino_channel / dino_global)
ResNet18Encoder / SmallResNet / SmallResNetGeM / ResNetSpatial
ViTEncoder(image_size, patch_size, width, depth, heads, ...)      # LeWM's from-scratch HF-ViT-equivalent + projector, CLS token
ProprioceptiveEmbedding / DummyRepeatActionEncoder                    # -> (b, t, 1, emb_dim)
ActionEmbedder(in_chans, emb_dim)                                # LeWM's action embedder -> (b, t, 1, emb_dim)
ViTPredictor(*, num_hist, num_pred, fusion: Fusion, num_action_repeat, depth, heads, ...)
AdaLNPredictor(*, num_hist, num_pred, depth, heads, ...)          # LeWM's causal AdaLN-zero transformer + pred_proj
VQVAEDecoder / TransposedConvDecoder                                   # Decoder
AvgPoolHead / FlattenPoolHead / MLPPoolHead                            # Head, z[VISUAL] -> (b, t, d)
```

```python
# models/jepa_wm.py
class JEPAWorldModel(WorldModel):
    encoder: Encoder
    action_encoder: Encoder
    predictor: Predictor
    heads: nn.ModuleDict[str, Head]  # {"decoder", "agg", ...}, any subset
    objective: Objective
    num_hist: int
    num_pred: int  # copied from the predictor at init
    # which parameters train is requires_grad, set before composition: build_jepa_wm applies the
    # train_encoder / train_action_encoder / train_predictor config flags (visual | action + proprio
    # tokenizers | predictor); a head with trainable=False is frozen here

    # encode / predict / rollout / rollout_from_z / head / decode: inherited from WorldModel

    def forward(self, obs, act) -> JEPAWorldModelOutput:
        z = self.encode(obs)
        z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])
        ctx = LossContext(
            obs=obs,
            act=act,
            z=z,
            z_pred=z_pred,
            z_tgt=z[:, self.num_pred :],
            heads=self.heads,
            split=self.encoder.split,
        )
        logs = self.objective(ctx)
        return JEPAWorldModelOutput(loss=logs["loss"], logs=logs, z=z, z_pred=z_pred)
```

```python
# models/objectives/base.py
class TargetMode(StrEnum):   SG = "stop-grad"; ONLINE = "online"; EMA = "ema"
class LatentSource(StrEnum): Z = "z"; Z_PRED = "z_pred"

@dataclass
class LossContext:
    obs: dict[Modality, Tensor]; act: Tensor
    z: Tensor; z_pred: Tensor; z_tgt: Tensor
    heads: Mapping[str, Head]
    split: Callable[[Tensor], dict[Modality, Tensor]]
    z_split / z_pred_split / z_tgt_split               # cached_property, computed on first use

class Loss(nn.Module, ABC):                            # one field vocabulary for every term (objectives.md)
    params: ClassVar[tuple[str, ...]] = ()             # the term's own hyperparameters, declared by name
    head: str | None = None                            # the head this term scores; None = the latent directly
    source: LatentSource = LatentSource.Z              # the latent scored: z | z_pred
    modality: Modality | None = None                   # the observation stream scored; None = the fused latent
    target: TargetMode | None = None                   # how the target side is built and whether it is cut
    detach: bool = False                               # cut the source: the term then trains only its head
    def __init__(self, *, weight: float = 1.0)
    @abstractmethod
    def forward(self, ctx) -> Tensor                   # unweighted scalar

class Objective(nn.Module):                            # the weighted sum, nothing else
    def __init__(self, *, losses: Mapping[str, Loss])
    def forward(self, ctx) -> dict[str, Tensor]:
        logs = {name: term(ctx) for name, term in self.losses.items()}
        logs["loss"] = sum(self.losses[n].weight * v for n, v in logs.items())
        return logs
```

[objectives.md](objectives.md) lists the loss terms (`pred_mse`, `recon_mse`,
`var`, `covar`, `curv`, `sigreg`), defines each field and shows how to add a
term.

### Model factory

`build_jepa_wm(cfg, action_dim, proprio_dim)` (`jepa_agent/models/build.py`)
derives every dependent quantity from the config and the raw data dims alone.
These are the predictor's token count and width, the tokenizer input channels
and the decoder width. The same factory therefore serves training, planning and
checkpoint loading.

The submodule attribute names `encoder`, `action_encoder`, `predictor`, `heads`
and `objective` are a stable contract. Checkpoint components map onto them
directly, and test-time adaptation reaches parameters through them.

## Encoders and fusion

Visual backbones, the action and proprio vector encoders and the fused
observation encoder all implement `Encoder`. A vector encoder emits one token
per frame, so fusion is plain tensor algebra.

`VisualProprioEncoder` owns the visual backbone and the optional proprio
encoder, and fuses them according to `Fusion`.

- `BROADCAST` (legacy `concat_dim=1`) repeats proprio `num_proprio_repeat`
  times, copies it onto every visual token and concatenates it on the
  embedding axis, so the tokens get wider.
- `TOKEN` (legacy `concat_dim=0`) adds proprio as one extra token per frame.

`ViTPredictor` fuses the action embedding the same way in front of the
transformer, and returns only the observation part of every token. One config
key, `model.fusion`, sets both, so the latent layout is a single knob and `z`
never carries actions.

`encoder.split(z)` returns the per-modality views `Modality.VISUAL` and
`Modality.PROPRIO`. When proprio is ablated (`model/proprio_encoder=none`), the
`PROPRIO` key is absent and every consumer still works.

To add a new kind of fusion, such as cross-attention or FiLM, write a new
`Encoder` subclass for the observation side and a new `Predictor` for the
action side.

## Heads

A `Head` reads something other than the next latent off the latent. It
receives `encoder.split(z)` and returns one tensor. Heads are optional, and you
add them by name to `model.heads` with `model/head@model.heads.<name>=<option>`.
They are saved as one `heads` checkpoint component. At inference you call one
with `wm.head(name, z)`, and `wm.decode(z)` is shorthand for the `decoder`
head.

- `decoder` returns pixels, for reconstruction training and rollout
  visualization.
- `agg` returns a pooled global feature that a loss term or a planner cost can
  use. `MLPPoolHead` is the straightening paper's `agg_type=mlp` head, and
  `AvgPoolHead` and `FlattenPoolHead` are the other two options.

Each model defines its own heads. Building the model fails if a loss term
names a head the model does not have. It also fails if a trainable head is not
used by any loss term, because that head would never get a gradient and
distributed training would stop with an error. A head kept for inference only
sets `trainable: false`.

A head's `trainable` flag says only whether the head's own parameters train.
The loss term's `detach` flag decides whether the loss through that head also
trains the encoder and predictor. The two flags are independent. The default
reconstruction trains the decoder on detached latents, while a frozen head with
an attached term trains the representation through it.

## Objective

`Objective` (`jepa_agent/models/objectives/base.py`) runs every configured
`Loss` term on the `LossContext` that `forward` fills, and sums
`weight · value`. A term with weight 0 is logged but not trained on. You
compose terms from config and ablate one by deleting it on the command line.

Every term uses the same five fields: `head`, `source`, `modality`, `target`
and `detach`. Each term owns its gradient decisions. For example, `pred_mse`
cuts the target side with `target: stop-grad`, and a term that scores a head
cuts its input with `detach`.

[objectives.md](objectives.md) has the full contract, the table of terms and
the trainer's `decoder_start_epoch` gate. It also lists the defaults that
paper parity depends on, which keep `pred_recon_mse` at weight 0 and have the
decoder decode detached latents.

## Checkpoints

`jepa_agent/models/checkpoint.py` writes checkpoints in format v2. They are
safe to read with `torch.load(weights_only=True)`. A checkpoint holds one
`state_dict` per component (`encoder`, `action_encoder`, `predictor`, `heads`
and `objective`), the resolved `model` config node as YAML, `action_dim` and
`proprio_dim`, optional per-optimizer states and free-form `meta`.

`load_jepa_wm(path)` rebuilds the model with `build_jepa_wm` from the stored
config and loads every component with `strict=True`.

Format v1 checkpoints upgrade on load. Their weights have the same shapes, so
the loader only renames keys and rewrites the config.

| v1 | v2 |
|---|---|
| `encoder.*` | `encoder.visual.*` |
| `proprio_encoder.*` | `encoder.proprio.*` |
| `decoder.*` | `heads.decoder.*` |
| the old encoder pooling head | `heads.agg.*` |
| config `conditioning` | `fusion` |
| config `target` / `regularizers` | `objective` |

## Exported weights

An export is a shareable copy of a finished run's model.
`export_weights(checkpoint, out_dir)` (`jepa_agent/models/export.py`) writes
it, and so does `python -m jepa_agent.models.export <checkpoint> <out_dir>`.

### Export files

An export directory holds two files.

- `model.safetensors` is the state dict of the model the checkpoint rebuilds,
  which is exactly what `load_jepa_wm` builds. It holds tensors only, with no
  optimizer or resume state. Leftovers that the load drops, such as a
  projector's unused norm stack, are not exported.
- `config.json` holds the `model` config node, `action_dim` and `proprio_dim`,
  the provenance and a `sha256` map of the export's own files. The provenance
  is the checkpoint's sha256, its env, epoch and frameskip, and the git commit
  and dataset the checkpoint recorded.

Export is deterministic, so the same checkpoint always gives identical bytes.
The trainer's end-of-run export (`training.export_weights`) and the CLI produce
the same files. The trainer writes its export to `export/` next to
`checkpoints/model_latest.pt`, and only at the end of a successful run. If the
save cadence did not reach the final state, the trainer checkpoints it first.

An export cannot be used to resume training.

### Export loading

`load_jepa_wm` accepts an export directory in place of a checkpoint file and
builds the same model. If `config.json` records a `sha256` map, the loader
checks the files against it. An export that has no map loads without the
check.

The loader also validates the model node before it builds anything. The
`sha256` map covers the weights but not the config, and the loader
instantiates whatever the config names. Every `_target_` must therefore be a
class inside the `jepa_agent` package, and no string may be a hydra
interpolation or resolver. Push runs the same check (`hub.check_model_config`),
so a published model is one that loads. A `.pt` checkpoint loads without this
check, because only the jepa-agent trainer writes that file.

## Model publishing

Publishing is a separate step and never runs automatically after training.
You export the checkpoint and then push the export.

```bash
ja model export <checkpoint> <out_dir>
ja model push <out_dir> --name <name> --license <spdx>
```

Export is compute, because it loads the checkpoint and rebuilds the model. On a
cluster, run it in a job with
`bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>`.
`ja model export` prints this command when it refuses to run on a login node.
For new runs, the trainer's `training.export_weights` already writes the
export.

### Push

Push uploads to the model repo `agentic-learning-ai-lab/jepa-agent-<name>`,
where the name follows `<env>-<encoder>-<arm>`. It copies the export into a
staging directory that only this push uses and verifies the copy. It then
uploads exactly three files from that copy, which are `model.safetensors`, a
`config.json` rebuilt from an allowlist of validated fields, and a model card
generated from those fields.

Because of the private staging copy, a re-export running during the push or a
second push of the same export cannot mix files from two exports in one repo.

Nothing uploaded names a local filesystem path. Every published field is a
validated token, and a local dataset is published as its last path component
alone. Any other value refuses the push, including a path anywhere in the
config and Markdown structure that the card would quote. A scan for words that
look like paths runs as a second check before anything is sent.

### Licenses and cards

The license is required and must be one of the Hub's license ids, such as
`mit` or `cc-by-4.0`. The push is private by default. The card of a model with
a DINO encoder credits DINOv2 (Apache-2.0, Meta).

You can pass a `ja bench table --format json` output with `--results`. The
card quotes it only if its checkpoint identity matches the export's digests.

### Published models

`ja model fetch <name>[@<rev>]` downloads a published model and verifies it
against its `sha256` map. A published model also loads by reference.
`load_jepa_wm("hf://<org>/<name>@<rev>")` resolves the model repo's snapshot
and verifies it the same way as a fetch.

A bench spec's `checkpoint.path` may be such a reference. At submit it is
pinned to its immutable commit, as a dataset is, and the spec's sha256 names
`model.safetensors`. The run's manifest and record carry the repo and commit.

## Consumers

The consumer surface is `WorldModel` in `models/base.py`. It composes
`encoder`, `action_encoder`, `predictor` and `heads`, and implements `encode`,
`predict`, `rollout` and `head`/`decode` once for every model family.
`JEPAWorldModel` adds the objective and `forward`, and `TDMPC2` adds its value
heads and update. `load_model` returns a `WorldModel`, and the evaluator, the
planning session and the open-loop eval are typed against it.

### Consumer contracts

`WorldModel` is the contract for planners that score rollouts with an external
objective, such as GD and CEM. They use `encode`, `predict`, `rollout`, `head`
and `encoder.split`.

MPPI needs more from its model, namely a reward prediction, a Q estimate, a
policy prior and the action bound. That is a **second** consumer contract.
TD-MPC2 is the only family that satisfies it, so the contract is the
`_MODEL_SURFACE` tuple of names in `planning/planners/mppi.py`, checked at
construction. MPPI accepts `objective_fn` and ignores it. The
[roadmap](../roadmap.md) tracks what changes when a second value-based family
arrives.

### TD-MPC2 value heads

TD-MPC2's reward, Q-ensemble and policy heads are **not** in `heads`, by
design. Members of `heads` are inference readouts. Each is a function of
`encoder.split(z)` alone, saved in the one `heads` checkpoint component and
fittable after training by the decoder probe.

The value heads are different. They take the action and the goal latent, the Q
ensemble keeps an EMA target copy, and all of them are training state of the
TD objective. They are therefore attributes of the TD-MPC2 model itself. The
decoder probe cannot reach them, and `head(name, z)` keeps its signature.

### Planners and agents

Agents and the GD and CEM planners use the model only through `encode`,
`predict`, `rollout`, `head` and `encoder.split`. MPPI also uses the second
contract above. Test-time adaptation chooses which parameters to
adapt on the agent side, with the `select_params` modes in `agents/adajepa.py`.
It applies them to the visual backbone `encoder.visual`, so the model
components carry no adaptation logic.

[agents.md](agents.md) describes acting and adaptation, and
[envs.md](envs.md) describes the environment side. Nothing in the models,
planning or training code imports a concrete env.

### Decoder fitting

You can fit a decoder after training on any `WorldModel` checkpoint with
`training/train_decoder.py` (root config `train_decoder`). It freezes the model
and attaches a `model/head` recipe under `heads.decoder`. The head is stored
with `trainable: false`, so no objective term has to read it. The script fits
it by `ReconMSE` on the encoder latents.

The script can also fit on the model's own rollout predictions. That option is
off by default, because a decoder trained on predictions hides prediction
error.

## wandb logging

All logging goes through `jepa_agent.logging.init_wandb` and the `wandb.*`
config keys `entity`, `project` and `mode`. Project names live only in config.
The default `mode: disabled` returns a no-op logger without importing wandb, so
tests and CI run offline.

Training logs the per-epoch means of the objective's `logs`, with one metric
per term named after the term, plus open-loop rollout errors. Planning logs the
per-replan success rates (`mpc/success_rate`, written as each replan finishes)
and `adajepa/pred_loss`. A resumed run reuses the run id stored in the
checkpoint's meta.

## Reproducibility notes

- Call `seed_everything` **before** you construct a dataset.
  `TrajSlicerDataset` permutes its windows with the global numpy RNG at
  construction, which is why the loaders use `DataLoader(shuffle=False)`. Goal
  sampling uses the global `random` module in a fixed call order. Reordering
  these calls silently changes the training curricula and the evaluation sets.
- `cv2` resize and blur are part of PushT's observation function. Never swap
  them for PIL or scikit-image equivalents.

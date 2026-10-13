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

The contracts live in `jepa_agent/models/base.py` and
`jepa_agent/models/objectives/base.py`; shapes are `(batch, time, tokens,
width)` throughout. Design axes deliberately left open (predictor carried
state, compressed context, hook-based logging) are recorded in
[../tbd.md](../tbd.md).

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

The terms (`pred_mse`, `recon_mse`, `var`, `covar`, `curv`, `sigreg`), what
each field means, and how to add one are in [objectives.md](objectives.md).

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

`trainable` on a head only says whether the head's own parameters train.
Whether the loss through that head also trains the encoder and predictor is
the `detach` flag of the loss term. The two are independent: the default
reconstruction trains the decoder on detached latents, and a frozen head with
an attached term trains the representation through it.

## The objective: a weighted sum

`Objective` (`jepa_agent/models/objectives/base.py`) runs every configured
`Loss` term on the `LossContext` that `forward` fills and sums
`weight · value`; weight 0 logs a term without training on it. Every term
uses the same five fields (`head`, `source`, `modality`, `target`, `detach`)
and owns its gradient decisions: `pred_mse` cuts the target side with
`target: stop-grad`, a head-scoring term cuts its input with `detach`. Terms
compose N-of-a-group from config and ablate with a CLI delete. The full
contract, the per-term table, the parity-critical defaults (`pred_recon_mse`
stays at weight 0; the decoder decodes detached latents), and the trainer's
`decoder_start_epoch` gate are in [objectives.md](objectives.md).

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

## Exported weights

`export_weights(checkpoint, out_dir)` (`jepa_agent/models/export.py`, also
`python -m jepa_agent.models.export <checkpoint> <out_dir>`) writes a
shareable copy of a finished run's model: `model.safetensors` — the state dict
of the model the checkpoint rebuilds, exactly what `load_jepa_wm` builds
(legacy leftovers the load drops, such as a projector's unused norm stack, are
not exported), tensors only, no optimizer or resume state — and
`config.json`, holding the `model` config node, `action_dim`/`proprio_dim`,
and provenance (the checkpoint's sha256, its env, epoch, frameskip, and the git
commit and dataset it recorded) plus a `sha256` map of the export's own files.
Export is deterministic: the same checkpoint gives identical bytes, and the
trainer's end-of-run export
(`training.export_weights`, written to `export/` next to
`checkpoints/model_latest.pt`, only at the end of a successful run — the final
state is checkpointed first when the save cadence did not reach it) and the
CLI produce the same files. `load_jepa_wm` accepts an export directory like a
checkpoint file and builds the same model, checking it against that `sha256`
map when `config.json` records one (an export from before the map existed
loads without one) and validating the model node before anything is built:
the map covers the weights, not the config — which the repo's writer can
change — and what the config names is instantiated, so every `_target_`
must be a class inside the `jepa_agent` package and no string a hydra
interpolation or resolver. That is the same check (`hub.check_model_config`)
the push applies, so what is published is what loads; a `.pt` checkpoint, a
file only our trainer writes, loads without it. An export is not resumable.

Publishing is explicit, never automatic after training: `ja model export
<checkpoint> <out_dir>`, then `ja model push <out_dir> --name <name>
--license <spdx>`. Export is compute — it loads the checkpoint and rebuilds
the model — so on a cluster it runs in a job (`bin/ja submit --
python -m jepa_agent.models.export <checkpoint> <out_dir>`, the command
`ja model export` names when it refuses on a login node); the trainer's
`training.export_weights` covers new runs. Push copies the export into a
staging directory only that push owns, verifies that copy, and uploads
exactly three files from it — `model.safetensors`, the `config.json`
rebuilt from an allowlist of validated fields, and a card generated from
those — to the model repo `agentic-learning-ai-lab/jepa-agent-<name>` (the
name follows `<env>-<encoder>-<arm>`), so neither a re-export running while
the push runs nor a second push of the same export can put files from two
exports in one repo; and nothing uploaded names a local filesystem path:
every published field is a validated token (a dataset that was local is
published as its last path component alone), a value that is not one — a
path, wherever it lives, or Markdown structure the card would quote —
refuses the push, and a scan for path-looking words backs it up before
anything is sent. `ja model fetch <name>[@<rev>]` downloads one back,
verified against that `sha256` map. The license is required and must be one
of the Hub's license ids (`mit`, `cc-by-4.0`), the push is private
by default, and a DINO encoder's card credits DINOv2 (Apache-2.0, Meta); a
`ja bench table --format json` output passed with `--results` is quoted in
the card only after its checkpoint identity matches the export's digests. A
published model loads by reference — `load_jepa_wm("hf://<org>/<name>@<rev>")`
resolves the model repo's snapshot, verified like a fetch — and a bench
spec's `checkpoint.path` may be one: pinned to its immutable commit at
submit like a dataset, the spec's sha256 naming `model.safetensors`, with
the run's manifest and record carrying the repo and commit.

## Consumers

The consumer surface is `WorldModel` in `models/base.py`: the composition of
`encoder`, `action_encoder`, `predictor`, and `heads`, with `encode`, `predict`,
`rollout`, `head` / `decode` implemented once for every family (`JEPAWorldModel`
adds the objective and `forward`, `TDMPC2` its value heads and update). `load_model` returns a
`WorldModel`, and the evaluator, the planning session, and the open-loop eval
type against it.

A decoder can be fitted after the fact on any `WorldModel` checkpoint:
`training/train_decoder.py` (root config `train_decoder`) freezes the model,
attaches a `model/head` recipe under `heads.decoder` (stored `trainable: false`,
so no objective term has to read it), and fits it by `ReconMSE` on the encoder
latents — optionally also on the model's own rollout predictions, off by
default because a decoder trained on predictions hides prediction error.

### Two consumer contracts, and what `heads` may hold

`WorldModel` is the contract for planners that score rollouts with an
external objective (GD, CEM): `encode` / `predict` / `rollout` / `head` and
`encoder.split`. MPPI needs more from its model — a reward prediction, a Q
estimate, a policy prior, and the action bound — and that is a **second**
consumer contract. While TD-MPC2 is the only family that satisfies it, it
lives as the `_MODEL_SURFACE` name tuple in `planning/planners/mppi.py`,
checked structurally at construction. When a second value-based family
arrives, it becomes a `Protocol` (or mixin) next to `WorldModel` in
`models/base.py`, and `objective_fn` — which MPPI accepts and ignores — leaves
`BasePlanner` for the planners that use it (tracked on the roadmap, Phase 2).

TD-MPC2's reward, Q-ensemble and policy heads are **not** in `heads`, by
design. `heads` are inference readouts: functions of `encoder.split(z)`
alone, saved as one checkpoint component, and fittable after the fact by the
decoder probe. The value heads take the action and the goal latent, the Q
ensemble carries an EMA target copy, and they are training state of the
TD objective — so they are the family's own attributes, where the probe can
never reach them and `head(name, z)` keeps its signature.

Planners and agents consume the model only through `encode` / `predict` /
`rollout` / `head` and `encoder.split`. Test-time adaptation selects its
parameter subsets adaptation-side (`select_params` modes in
`agents/adajepa.py`), applied to the visual backbone `encoder.visual`;
components carry no TTA knowledge. Acting and adaptation are designed in
[agents.md](agents.md). Everything env-side is covered in [envs.md](envs.md);
nothing in models/planning/training imports a concrete env.

## wandb conventions

All logging is config-driven through `wandb.*` keys (`entity`, `project`,
`mode`) and `jepa_agent.logging.init_wandb`; project names live only in
config. The default `mode: disabled` returns a no-op logger without importing
wandb, so tests and CI run offline. Training logs per-epoch means of the
objective's `logs` (one metric per term, named after the term) plus open-loop
rollout errors; planning logs per-replan success rates (`mpc/success_rate`,
written as each replan finishes) and `adajepa/pred_loss`. Resume reuses the run id stored in checkpoint meta.

## Reproducibility notes

- `seed_everything` must run **before** dataset construction:
  `TrajSlicerDataset` permutes its windows with the global numpy RNG at
  construction (hence `DataLoader(shuffle=False)`), and goal sampling uses the
  global `random` module in a fixed call order. Reordering these calls silently
  changes training curricula and evaluation sets.
- `cv2` resize/blur are part of PushT's observation function — never swap them
  for PIL/scikit-image equivalents.

# Objectives

A `JEPAWorldModel` trains on one `Objective`, the weighted sum of its `Loss`
terms. Every term describes what it scores with the same five fields, and each
term decides for itself which side of its comparison carries a gradient. This
page explains those fields, lists the shipped terms and their configs, and
shows how to add a term. [world-model.md](world-model.md) explains how the
model's components compose.

## Weighted sum

The model's `forward` fills a `LossContext`, and the objective runs every
enabled term on it.

```
 forward(obs, act) ──► LossContext(obs, act, z, z_pred, z_tgt, heads, split)
                                          │
        objective(ctx) = Σ weight_i · term_i(ctx)   ──► {term_name: value, ..., "loss": total}
```

`Objective` (`jepa_agent/models/objectives/base.py`) sums `weight · value` over
the enabled terms and returns each term's value next to the total. A term with
weight 0 is logged but does not train. W&B metrics are named after the terms.

```python
# models/objectives/base.py
class TargetMode(StrEnum):   SG = "stop-grad"; ONLINE = "online"; EMA = "ema"   # ema: not implemented yet
class LatentSource(StrEnum): Z = "z"; Z_PRED = "z_pred"

@dataclass
class LossContext:
    obs: dict[Modality, Tensor]; act: Tensor
    z: Tensor          # (b, T, p, d)         encoder latents for the whole window
    z_pred: Tensor     # (b, num_hist, p, d)  predictions num_pred frames ahead of each history frame
    z_tgt: Tensor      # (b, num_hist, p, d)  the frames they target, z[:, num_pred:], attached
    heads: Mapping[str, Head]
    split: Callable[[Tensor], dict[Modality, Tensor]]   # encoder.split
    z_split / z_pred_split / z_tgt_split                # cached_property, computed on first use

class Loss(nn.Module, ABC):
    params: ClassVar[tuple[str, ...]] = ()  # the term's own hyperparameters, declared by name
    head: str | None = None                 # the head this term scores; None = scores the latent directly
    source: LatentSource = LatentSource.Z   # the latent scored: z | z_pred
    modality: Modality | None = None        # the observation stream scored; None = the fused latent
    target: TargetMode | None = None        # how the target side is built and whether it is cut
    detach: bool = False                    # cut the source from the graph: the term then trains only its head
    def __init__(self, *, weight: float = 1.0)          # weight 0 logs the term without training on it
    enabled: bool                                       # trainer switch; a disabled term is neither computed nor logged
    @abstractmethod
    def forward(self, ctx: LossContext) -> Tensor       # unweighted scalar

class Objective(nn.Module):                             # the weighted sum, nothing else
    def __init__(self, *, losses: Mapping[str, Loss])
    def forward(self, ctx) -> dict[str, Tensor]
```

## Fields

A term scores a **source** latent against a **target**, possibly through a
**head**. The five fields on `Loss` are the only names for these concepts, and
no term introduces another word for the same thing. A term's constructor
exposes only the fields it can honor. A field with a single legal value is set
in the class body rather than offered as a knob.

`modality` must name a stream that the encoder produces, one of the views in
`encoder.modalities` that `split` returns. Building a term fails if it names
any other stream, as it does for a term that names a missing head.

A term may also take hyperparameters of its own math, such as `sigreg`'s slice
count. It takes them as plain keyword arguments with its reference defaults
and declares their names in `params` on `Loss`. Every declared name must be a
real constructor argument, and no name may rename a concept that a shared
field already covers.

### Gradient knobs

Each gradient knob is named after the side of the comparison it cuts.

- **`target`** builds the target side. `stop-grad` cuts it, while the source
  side stays attached, so the term still trains the predictor and, through the
  history frames, the encoder. `online` keeps both sides attached and needs
  an anti-collapse term, such as `var`/`covar` or `sigreg`. `ema` names a separate slow encoder
  rather than a cut, so `target` is an enum and not a flag. The `ema` mode is
  not implemented, and constructing `PredMSE` with it raises an error.
- **`detach`** cuts the source, the latent a head reads. With `true` only the
  head trains and the representation is untouched. With `false` the head's
  loss also reaches the encoder, and the predictor too when `source: z_pred`.

Each term has exactly one live knob, because the other side has nothing to
cut. `pred_mse` has no head and its source must train the predictor, while
`recon_mse` scores pixels, which carry no graph.

`detach` on a term and `trainable` on a head are separate settings.
`trainable` says whether the head's own parameters train, and `detach` says
whether the loss through the head also reaches the encoder. The default
reconstruction trains the decoder on detached latents, and a frozen head with
an attached term trains the representation through it.

### Fields per term

The first table gives each term's fields and the ones its constructor exposes.
The second gives what each term trains under the shipped defaults
(`model/objective=jepa`).

| term | head | source | modality | target | detach | constructor exposes |
|---|---|---|---|---|---|---|
| `pred_mse` | none | `z_pred`, fixed | fused, or one stream | `stop-grad` / `online` | false, fixed | `target`, `modality` |
| `recon_mse`, `pred_recon_mse` | `decoder` | `z` / `z_pred` | `visual` | none: pixels | true / false | `head`, `source`, `modality`, `detach` |
| `var`, `covar` | none | `z` | fused | none | false | nothing |
| `curv` | `agg` or none | `z` | `visual` | none | false | `head` |
| `sigreg` | none | `z` | fused | none | false | its six `params` |

| term | scores | trains |
|---|---|---|
| `pred_mse` | `z_pred` vs `z_tgt` | encoder via the history frames, predictor |
| `recon_mse` | `decoder(z)` vs `obs[visual]` | the decoder only |
| `pred_recon_mse`, weight 0 | `decoder(z_pred)` vs the predicted frames | nothing; logged |
| `var`, `covar` | `z` | encoder |
| `curv` | `heads[agg](z)` or `z[visual]` per token | encoder, plus the `agg` head |
| `sigreg` | `z` against the isotropic Gaussian | encoder |

## Terms

- `PredMSE(target=stop-grad|online, modality=None)`
  (`objectives/prediction.py`) is the 1-step latent MSE. It shares
  `prediction_mse` with AdaJEPA test-time adaptation, so both optimize the
  identical quantity. The shipped config sets `stop-grad` to prevent collapse.
  The class default is `online`, the regime prone to collapse, which a config
  selects with `model.objective.losses.pred_mse.target=online`. `modality`
  scores one stream of the split views, typically at weight 0 for monitoring.
- `ReconMSE(head="decoder", source=z|z_pred, modality=visual, detach=True)`
  (`objectives/reconstruction.py`) is the pixel MSE of a decoder head against
  the observed frames. `source=z_pred` scores the decoded predictions against
  the frames they predict. The shipped `pred_recon_mse` keeps that variant at
  weight 0 to match the original implementation, so do not "fix" it by giving
  it weight.
- `Var`, `Covar` (`objectives/vicreg.py`) are the two VICReg terms on the
  fused latent over all frames. Their math is verbatim from the original
  codebase, so parity tests can pin it. There is no invariance term, because
  prediction plays that role.
- `Curv(head=None|agg)` (`objectives/curvature.py`) is temporal
  straightening, `1 - cos` between successive latent differences. Without a
  head it is taken per visual token, and with a pooling head it is taken on
  the pooled global feature, the paper's `aggcos`. Construction checks that
  the head name matches a registered head.
- `SigReg(num_slices=256, num_points=17, t_max=3.0, slice_seed=0, width_scaled=False, per_frame=False)`
  (`objectives/sigreg.py`) is LeJEPA's sketched isotropic-Gaussian
  regularizer. It is the Epps--Pulley statistic of the latents' projections
  onto random unit directions, which enforces zero mean and unit variance
  along every slice, so the term needs no separate mean or variance term.
  Directions are redrawn on every training forward from a checkpointed step
  counter. Under a process group the statistic is reduced across ranks before
  squaring, so every rank scores the whole batch. `per_frame=True` scores each
  time step as its own population and averages over frames, as in LeWM.

## Configs

The `model/objective` group picks a whole objective. The `model/loss` group
holds single terms to compose into one. The default objective is `jepa`.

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

- `model/objective=latent` keeps `pred_mse` only. Pair it with
  `model/head@model.heads.decoder=none`.
- Terms compose N-of-a-group, as in
  `+model/loss@model.objective.losses.var=var` and
  `+model/loss@model.objective.losses.curv=curv`. To ablate a term, delete it
  on the command line with `'~model.objective.losses.var'`.
- `+model/loss=curv_pooled` is the one-file recipe for pooled curvature. It
  registers the `agg` head and names it in the `curv` term, so the head name
  is written once.

## Training

### Head checks

Each model defines its own heads. Building the objective fails if a loss term
names a head the model does not have. It also fails if a trainable head is not
used by any loss term, because that head would never get a gradient and
distributed training would stop with an error. Mark a head that is kept only
for inference with `trainable: false`.

### Decoder schedule

Before `training.decoder_start_epoch`, the trainer disables every term whose
`head` is `decoder` by setting `enabled = False`. The step then neither
decodes nor scores reconstructions, and the total loss leaves those terms out.
From that epoch on the terms run whether or not the head is trainable, so a
frozen decoder still scores and an attached term still trains the
representation through it.

This schedule leaves parameters without a gradient, so DDP runs with
`find_unused_parameters` when `decoder_start_epoch` is later than 1. Otherwise
DDP requires every parameter with `requires_grad` to receive a gradient on
every step. A module that builds a layer its `forward` never uses fails at the
second iteration, and `tests/models/test_ddp_readiness.py` checks every
shipped recipe for this.

### Optimizer groups

Terms are `nn.Module`s and are checkpointed with the objective. Optimizer
groups are config under `training.optimizers`, each with world-model attribute
paths, a `torch.optim` class and an lr. A head gets a group like any other
module, so the recipe that adds a head also adds its group.
`+model/loss=curv_pooled`, for example, registers `agg` and its optimizer in
one file. No shipped term owns parameters. A term that did would need a group
too, and the trainer's coverage check reports a missing group at startup.

## Adding a term

1. Subclass `Loss` in the family's module under `models/objectives/`, or in a
   new module, and read tensors from the `LossContext` only.
2. Use the declared fields for the concepts they name. Set fixed sides in the
   class body (`source = LatentSource.Z_PRED`) and expose the live ones as
   keyword-only constructor arguments. A new concept gets a new field on
   `Loss` with its one-line meaning, not a private name on one term.
   Hyperparameters of the term's own math become keyword arguments declared
   in `params`.
3. Set `self.head` when the term reads a head, so that construction can check
   it and the trainer can schedule it.
4. Export the term from `models/objectives/__init__.py`. Add a
   `model/loss/<name>.yaml` with one comment per knob, and pin the math in
   `tests/models/test_objective_terms.py`.

The same test file checks the contract for every `Loss` subclass in the
package.

- Each subclass takes only `weight`, the declared fields and its own `params`
  as named arguments, and a `**kwargs` catch-all is refused.
- Every declared name is a real constructor argument that shadows no shared
  field.
- The declarations equal a reviewed allowlist, `TERM_PARAMS`, so a renamed
  shared concept cannot authorize itself.
- Each field holds the declared type on every shipped term.

# Objectives

How a `JEPAWorldModel` is trained: the `Objective` is a weighted sum of `Loss`
terms, every term speaks one field vocabulary, and each term owns its own
gradient decisions. Component composition is in
[world-model.md](world-model.md); this page covers what the objective scores
and how to add a term.

## The weighted sum

```
 forward(obs, act) ──► LossContext(obs, act, z, z_pred, z_tgt, heads, split)
                                          │
        objective(ctx) = Σ weight_i · term_i(ctx)   ──► {term_name: value, ..., "loss": total}
```

`Objective` (`jepa_agent/models/objectives/base.py`) runs every enabled term on
the context the model's `forward` filled and sums `weight · value`. Weight 0
logs a term without training on it. W&B metrics are named after the terms.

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

## The field contract

A term scores a **source** latent, possibly through a **head**, against a
**target**. The five fields on `Loss` are the only names for these concepts;
a term never introduces another word for the same thing. Its constructor
exposes only the fields it can honor, and a field with a single legal value
is set in the class body, not offered as a knob.

A term may also have hyperparameters of its own — knobs of its math, not of
the shared concepts (`sigreg`'s slice count, say). It takes them as plain
keyword arguments with its reference defaults and declares their names in
`params` on `Loss`; every declared name must be a real constructor argument,
and none may rename a concept a shared field already covers. The contract
tests hold each declaration to a reviewed allowlist, `TERM_PARAMS`, so a
renamed shared concept cannot self-authorize.

The gradient knob is named after the side it cuts:

- `target: stop-grad` cuts the **target side** of a comparison. The source
  side stays attached, so the term still trains the predictor and, through
  the history frames, the encoder. `online` keeps both sides attached and
  needs `var`/`covar` against collapse. `ema` is a separate slow encoder, not
  a detach, which is why `target` is an enum and not a flag.
- `detach: true` cuts the **source**, the latent a head reads. Only the head
  trains; the representation is untouched. `false` lets the head's loss reach
  the encoder, and the predictor too when `source: z_pred`.

Each term has exactly one live knob, because the other side has nothing to
cut: `pred_mse` has no head and its source must train the predictor;
`recon_mse` scores pixels, which carry no graph.

`modality` must name a stream the encoder produces, `encoder.modalities`, the
tuple of views `split` returns; a term that names another fails at
construction, like a term that names a missing head.

| term | head | source | modality | target | detach | constructor exposes |
|---|---|---|---|---|---|---|
| `pred_mse` | none | `z_pred`, fixed | fused, or one stream | `stop-grad` / `online` | false, fixed | `target`, `modality` |
| `recon_mse`, `pred_recon_mse` | `decoder` | `z` / `z_pred` | `visual` | none: pixels | true / false | `head`, `source`, `modality`, `detach` |
| `var`, `covar` | none | `z` | fused | none | false | nothing |
| `curv` | `agg` or none | `z` | `visual` | none | false | `head` |
| `sigreg` | none | `z` | fused | none | false | its six `params` |

What each term trains under the shipped defaults (`model/objective=jepa`):

| term | scores | trains |
|---|---|---|
| `pred_mse` | `z_pred` vs `z_tgt` | encoder via the history frames, predictor |
| `recon_mse` | `decoder(z)` vs `obs[visual]` | the decoder only |
| `pred_recon_mse`, weight 0 | `decoder(z_pred)` vs the predicted frames | nothing; logged |
| `var`, `covar` | `z` | encoder |
| `curv` | `heads[agg](z)` or `z[visual]` per token | encoder, plus the `agg` head |
| `sigreg` | `z` against the isotropic Gaussian | encoder |

`detach` on a term and `trainable` on a head are separate: `trainable` says
whether the head's own parameters train, `detach` whether the loss through
the head also reaches the encoder. The default reconstruction trains the
decoder on detached latents; a frozen head with an attached term trains the
representation through it.

Tests pin the contract (`tests/models/test_objective_terms.py`): every `Loss`
subclass in the package takes only `weight`, the declared fields, and its own
`params` as named arguments (a `**kwargs` catch-all is refused); every
declared name is a real constructor argument that shadows no shared field;
the declarations equal the reviewed `TERM_PARAMS` allowlist; and each field
holds the declared type on every shipped term.

## The terms

- `PredMSE(target=stop-grad|online, modality=None)`
  (`objectives/prediction.py`) — the 1-step latent MSE, sharing
  `prediction_mse` with AdaJEPA test-time adaptation so both optimize the
  identical quantity. `stop-grad` is the default anti-collapse; `online`
  (`model.objective.losses.pred_mse.target=online`) is the collapse-prone
  regime. `modality` scores one stream of the split views, typically at
  weight 0 for monitoring.
- `ReconMSE(head="decoder", source=z|z_pred, modality=visual, detach=True)`
  (`objectives/reconstruction.py`) — pixel MSE of a decoder head against the
  observed frames. `source=z_pred` scores the decoded predictions against the
  frames they predict; the shipped `pred_recon_mse` keeps it at weight 0,
  mirroring the original implementation. Do not "fix" it by giving it weight.
- `Var`, `Covar` (`objectives/vicreg.py`) — the two VICReg terms on the fused
  latent over all frames; the math is verbatim from the original codebase so
  parity tests can pin it. There is no invariance term: prediction plays that
  role.
- `Curv(head=None|agg)` (`objectives/curvature.py`) — temporal straightening,
  `1 - cos` between successive latent differences. Without a head it is taken
  per visual token; with a pooling head, on the pooled global feature (the
  paper's `aggcos`). The head name must match a registered head, checked at
  construction.
- `SigReg(num_slices=256, num_points=17, t_max=3.0, slice_seed=0, width_scaled=False, per_frame=False)`
  (`objectives/sigreg.py`) — LeJEPA's sketched isotropic-Gaussian regularizer:
  the Epps--Pulley statistic of the latents' projections onto random unit
  directions, which enforces zero mean and unit variance along every slice,
  so it needs no separate mean or variance term. Directions redraw on every
  training forward from a checkpointed step counter; under a process group
  the statistic reduces across ranks before squaring, so every rank scores
  the whole batch. `per_frame=True` scores each time step as its own
  population and averages over frames (LeWM's per-frame variant).

## Configs

`model/objective` picks a whole objective; `model/loss` holds single terms
for composition:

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

- `model/objective=latent` — `pred_mse` only; pair with
  `model/head@model.heads.decoder=none`.
- Terms compose N-of-a-group: `+model/loss@model.objective.losses.var=var`,
  `+model/loss@model.objective.losses.curv=curv`. Ablating one is a CLI
  delete, `'~model.objective.losses.var'`.
- `+model/loss=curv_pooled` is the one-file recipe for pooled curvature: it
  registers the `agg` head and names it in the `curv` term, so the head name
  is written once.

## Heads and the trainer

A term that names a missing head fails at construction, and so does a
trainable head that no term reads: its parameters would never receive a
gradient, and DDP's reducer would raise on them. A head kept for inference
only says `trainable: false`.

Before `training.decoder_start_epoch` the trainer disables every term whose
`head` is `decoder` (`enabled = False`), so the step neither decodes nor
scores reconstructions; the total loss excludes them. From that epoch on the
terms run whether or not the head is trainable: a frozen decoder still
scores, and an attached term still trains the representation through it.
Because that schedule leaves parameters unused, DDP runs with
`find_unused_parameters` when it is set.

DDP otherwise requires that every parameter with `requires_grad` receives a
gradient on every step; a module that builds a layer its `forward` never uses
fails at the second iteration. `tests/models/test_ddp_readiness.py` checks
this for every shipped recipe.

Terms are `nn.Module`s and checkpoint with the objective. Optimizer groups
are config, `training.optimizers`: world-model attribute paths, a `torch.optim`
class, an lr. Heads are groups like everything else, so the recipe that adds a
head adds its group (`+model/loss=curv_pooled` registers `agg` and its
optimizer in one file). No shipped term owns parameters; one that did would
need a group too, and the trainer's coverage check says so at startup.

## Adding a term

1. Subclass `Loss` in the family's module under `models/objectives/` (or a
   new one), and read tensors from the `LossContext` only.
2. Use the declared fields for the concepts they name. Set fixed sides in the
   class body (`source = LatentSource.Z_PRED`) and expose the live ones as
   keyword-only constructor arguments. A new concept gets a new field on
   `Loss`, with its one-line meaning, not a private name on one term;
   hyperparameters of the term's own math become keyword arguments declared
   in `params`.
3. Set `self.head` when the term reads a head, so construction can check it
   and the trainer can schedule it.
4. Export it from `models/objectives/__init__.py`, add a `model/loss/<name>.yaml`
   with one comment per knob, and pin the math in
   `tests/models/test_objective_terms.py`.

Deferred, with the extension point marked: the `ema` target (a slow encoder
owned by `PredMSE`; the enum value raises at construction today) and an
inverse-dynamics term reading an `idm` head.

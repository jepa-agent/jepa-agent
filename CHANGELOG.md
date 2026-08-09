# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

### Added

- `docs/design/world-model.md`: architecture design doc (component composition,
  the three strategy interfaces and how to extend each, checkpoint schema,
  env-suite adapter pattern, wandb conventions, reproducibility notes).
- `jepa_agent.training`: `Trainer` (accelerate-based epoch loop with the
  original per-component optimizer step gating and `decoder_start_epoch`;
  DDP via `accelerate launch`, no SLURM plumbing in code), per-component
  `build_optimizers`, latent error evals + open-loop rollout evaluation,
  `MetricAccumulator`, and config-driven `init_wandb` (``wandb.mode: disabled``
  never imports wandb). Checkpoints save/resume through the v1 schema,
  including all four optimizer states.
- Config groups `env/{pusht,pushobj}`, `dataset/pusht`,
  `planner/{gd,cem,mpc_gd,mpc_cem,adajepa_gd,adajepa_cem}`,
  `objective/{last,all,staged}`, `training/default`, and the `train`/`plan`
  roots.
- `projects/adajepa`: `train.py`/`plan.py` entry points and paper configs
  (frozen and test-time-adaptation arms), composing the packaged config tree
  via `pkg://jepa_agent.configs`.
- `jepa_agent.planning`: planners (`GDPlanner`, `CEMPlanner`, `MPCPlanner` with a
  clean `_target_`-based sub-planner config — no more in-place config mutation),
  planning objectives (`last`/`all`/`staged` registry), `PlanEvaluator`
  (side-by-side world-model/env rollouts, plots, videos), goal sources
  (`dset`/`random_action`/`random_state`/`file`/`segments` registry), and
  `PlanningSession` wiring it all together (roadmap phase 3).
- `jepa_agent.planning.adajepa`: test-time adaptation (`AdaJEPATrainer`, sharing
  `prediction_loss` with training and selecting parameters via the components'
  `tta_parameters()` accessors) and the per-sample `AdaJEPAMPCPlanner` with
  `recent<N>`/`hard<N>` replay buffers.
- `jepa_agent.checkpoint`: state-dict-only checkpoint schema v1
  (`torch.load(weights_only=True)`-safe) with per-component payloads, optimizer
  states, and a config snapshot for rebuild-on-load.
- `jepa_agent.envs.pusht`: the PushT/PushObj environment (physics preserved
  verbatim) with shape/visual shift support; env-boundary `CorruptionWrapper`
  (blur/salt-and-pepper/darken) driven by `ShiftSpec.visual.corruption`; env
  registry with `make_env` plus gymnasium ids `jepa_agent/PushT-v0`,
  `jepa_agent/PushObj-v0`.
- `jepa_agent.envs.vector`: `VectorAgentEnv` protocol with `SyncVectorAgentEnv`
  (per-sample `sub_env` views) and subprocess `AsyncVectorAgentEnv` built on
  gymnasium.
- `jepa_agent.data`: trajectory datasets (`TrajDataset`, `TrajSlicerDataset`,
  train/val splitting), the PushT dataset with public normalization stats, and
  torchcodec-backed `video_io.read_frames`.
- Hydra config groups `model/**` (encoder, predictor, decoder, action/proprio
  encoders, conditioning, target, regularizer) composed via
  `build_world_model`; proprio and regularizers are ablatable from the CLI.
- `jepa_agent.models`: world-model components (roadmap phase 2) — encoders
  (DINOv2, resnet18, from-scratch resnets, dummy), causal `ViTPredictor`
  (device-agnostic causal mask; multiple instances per process now work),
  decoders (VQVAE, transposed-conv), action/proprio tokenizers, and the
  `WorldModel` composition with a `build_world_model` factory.
- `jepa_agent.models.conditioning`: swappable `ActionConditioner` strategies
  (`TokenConcat`/`FeatureConcat`, the legacy `concat_dim` 0/1); proprio is
  optional end to end.
- `jepa_agent.losses`: shared `prediction_loss`, swappable target strategies
  (`StopGradTarget`/`OnlineTarget`; EMA-ready interface), and pluggable
  regularizers (`VICReg`, `Curvature`) composed as a config-driven dict.
- `jepa_agent.data`: `Preprocessor` and `default_transform`.
- `jepa_agent.utils`: trajectory-dict helpers, `seed_everything`, `cfg_to_dict`.
- Packaging extras `envs-pusht`, `train`, `eval`, `all`; new `test-extras` CI job
  running the full-dependency test tier.
- `jepa_agent.envs.core`: the `AgentEnv` protocol, `ShiftSpec` distribution-shift
  API, `EvalResult`, `BaseEnvWrapper`, and `stack_obs_dicts` (roadmap phase 1).
- Repository scaffold: src-layout package with packaged hydra configs, tiered test
  setup, CI gates (lint/types/test/lock/gitleaks), pre-commit hooks, branch
  protection script, and governance docs.

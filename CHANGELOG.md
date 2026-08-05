# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

### Added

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

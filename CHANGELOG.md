# Changelog

All notable changes are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [SemVer](https://semver.org) (0.x: minor = features, patch = fixes).

## [Unreleased]

### Added

- `jepa_agent.envs.core`: the `AgentEnv` protocol, `ShiftSpec` distribution-shift
  API, `EvalResult`, `BaseEnvWrapper`, and `stack_obs_dicts` (roadmap phase 1).
- Repository scaffold: src-layout package with packaged hydra configs, tiered test
  setup, CI gates (lint/types/test/lock/gitleaks), pre-commit hooks, branch
  protection script, and governance docs.

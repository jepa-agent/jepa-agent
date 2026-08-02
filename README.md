<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/icon-dark.svg">
  <img alt="jepa-agent: a robot head next to a latent-grid block" src="docs/assets/icon-light.svg" width="124">
</picture>

# jepa-agent

[![ci](https://github.com/agentic-learning-ai-lab/jepa-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/agentic-learning-ai-lab/jepa-agent/actions/workflows/ci.yml)

JEPA world models, planners, and environments for embodied agents.
[Agentic Learning AI Lab](https://agenticlearning.ai), New York University.

> **Private — unpublished research.** This repo is confidential until its first public
> release (lab policy: research is confidential until published). Do not share code,
> results, or ideas outside the lab.

## Quickstart

```bash
git clone git@github.com:agentic-learning-ai-lab/jepa-agent.git
cd jepa-agent
uv sync                      # creates .venv, installs package + dev tools
uv run pre-commit install    # local gates: ruff, gitleaks, large-file blocker
uv run pytest                # unit tests (slow/gpu tiers excluded by default)
```

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 is provisioned automatically.

## Layout

| Path | Purpose |
| --- | --- |
| `src/jepa_agent/` | The installable library: envs, models, planning, training (arriving in phases — see [roadmap](docs/roadmap.md)) |
| `src/jepa_agent/configs/` | Packaged hydra configs (`pkg://jepa_agent.configs`) — entry points never require running from the repo root |
| `projects/` | One directory per paper: thin entry points + configs composing on the library ([conventions](projects/README.md)) |
| `tests/` | Tiered tests: unit (default), `env`, `slow`, `gpu` markers |
| `scripts/` | Committed operational scripts and cluster launchers |
| `docs/` | Roadmap and design notes |

## Lifecycle

Private now → **public at first release, with full git history** (so: public-repo hygiene
from day 1, enforced by gitleaks and pre-commit). After the flip, unpublished research
continues on branches of the private `jepa-agent-dev` mirror and merges here at paper
release. Details and exact workflow: [RELEASING.md](RELEASING.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) (branching, gates, style, tests) and
[SECURITY.md](SECURITY.md) (what must never be committed) before your first PR.

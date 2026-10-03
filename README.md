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

On a laptop or workstation:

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
| `src/jepa_agent/` | The installable library: envs, models, planning, training ([roadmap](docs/roadmap.md)) |
| `src/jepa_agent/configs/` | Packaged hydra configs (`pkg://jepa_agent.configs`) — entry points never require running from the repo root |
| `projects/` | One directory per paper: thin entry points + configs composing on the library ([conventions](projects/README.md)) |
| `tests/` | Tiered tests: unit (default), `env`, `slow`, `gpu` markers |
| `bin/` | `ja`, the one entry point: `ja submit`, `ja data`, `ja doctor` |
| `scripts/` | Committed operational scripts and cluster launchers |
| `docs/` | Roadmap and design notes |

## Running on a cluster

Clone under `/scratch/$USER`, then:

```bash
cp scripts/slurm/env.example.sh env.sh && chmod 600 env.sh   # once
$EDITOR env.sh     # account, GPU and CPU partitions, image and dataset directories
source env.sh
bin/ja submit --gres=gpu:1 -t 4:00:00 -- python projects/adajepa/train.py
```

`submit` pulls the image and builds the `.venv` in a short CPU job when they are
missing or stale. `bin/ja` works without PATH changes and finds the checkout
itself; symlink it into `~/.local/bin` to type just `ja`. Setup, sweeps and
troubleshooting: [docs/cluster.md](docs/cluster.md).

## Lifecycle

Private now → **public at first release, with `main`'s full git history** (so: public-repo
hygiene from day 1, enforced by gitleaks and pre-commit). After that, unpublished research
continues on branches of the private `jepa-agent-dev` repo and lands in the public repo once
it can be public. Details and exact workflow: [RELEASING.md](RELEASING.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) (branching, gates, style, tests) and
[SECURITY.md](SECURITY.md) (what must never be committed) before your first PR.

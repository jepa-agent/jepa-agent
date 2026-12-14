<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/icon-dark.svg">
  <img alt="jepa-agent: a robot head next to a latent-grid block" src="docs/assets/icon-light.svg" width="124">
</picture>

# jepa-agent

[![ci](https://github.com/agentic-learning-ai-lab/jepa-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/agentic-learning-ai-lab/jepa-agent/actions/workflows/ci.yml)

jepa-agent is a Python package of JEPA world models, planners and environments
for embodied agents, from the
[Agentic Learning AI Lab](https://agenticlearning.ai) at New York University.
This README is for lab members setting it up: install, cluster jobs, the
repository layout and how to contribute.

> **Private, unpublished research.** This repo is confidential until its first
> public release, under the lab policy that research stays confidential until
> published. Do not share code, results or ideas outside the lab.

## Quickstart

You need [uv](https://docs.astral.sh/uv/), which provisions Python 3.12
automatically. To set up a laptop or workstation, clone the repo, sync the
environment and run the unit tests.

```bash
git clone git@github.com:agentic-learning-ai-lab/jepa-agent.git
cd jepa-agent
uv sync                      # creates .venv, installs package + dev tools
uv run pre-commit install    # local gates: ruff, gitleaks, large-file blocker
uv run pytest                # unit tests (slow/gpu tiers excluded by default)
```

## Cluster jobs

On a cluster, clone the repo under `/scratch/$USER`. Create `env.sh` once with
your account, partitions, image and dataset directories, then submit jobs with
`bin/ja submit`.

```bash
cp scripts/slurm/env.example.sh env.sh && chmod 600 env.sh   # once
$EDITOR env.sh     # account, GPU and CPU partitions, image and dataset directories
source env.sh
bin/ja submit --gres=gpu:1 -t 4:00:00 -- python projects/adajepa/train.py
```

`submit` pulls the image and builds the `.venv` in a short CPU job when either
is missing or stale. Jobs read LeRobot v3.0 collections from `DATASET_DIR`:
use your lab's converted copy, or download a published one with
`bin/ja data fetch <name>` once the first `submit` has built the venv.
`bin/ja` finds the checkout itself and works without PATH changes, and you can
symlink it into `~/.local/bin` to call it as plain `ja`.
[docs/cluster.md](docs/cluster.md) covers setup, sweeps and troubleshooting.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/jepa_agent/` | The installable library: envs, models, planning, training ([roadmap](docs/roadmap.md)) |
| `src/jepa_agent/configs/` | Packaged hydra configs (`pkg://jepa_agent.configs`) — entry points never require running from the repo root |
| `projects/` | One directory per paper: thin entry points + configs composing on the library ([conventions](projects/README.md)) |
| `tests/` | Tiered tests: unit (default), `env`, `slow`, `gpu` markers |
| `bin/` | `ja`, the one entry point: `ja submit`, `ja data`, `ja model`, `ja bench`, `ja doctor` |
| `scripts/` | Repo tooling (CI, docs build, Slurm launchers, PR checks), and in `scripts/diagnostics/` analysis and rendering for people to read; collectors, converters and task generators live in `src/` with a `python -m` entry |
| `docs/` | The documentation site: guides, environments, design notes, roadmap |

## Release status

The repo stays private until its first release, when it goes public with
`main`'s full git history. Every commit therefore follows public-repo
hygiene from the start, and gitleaks and pre-commit enforce it. The private
`jepa-agent-ops` repo holds the release procedure and says where unpublished
work lives after the release.

## Contributing

Before your first PR, read [CONTRIBUTING.md](CONTRIBUTING.md) for branching,
gates, style and tests, and [SECURITY.md](SECURITY.md) for what must never be
committed.

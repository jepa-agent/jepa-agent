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
| `scripts/` | Committed operational scripts and cluster launchers |
| `docs/` | Roadmap and design notes |

## Running on a cluster

On the cluster the sequence differs at the start: the clone goes under
`/scratch/$USER` and `env.sh` is sourced before the first sync, so nothing lands
under `$HOME` ([docs/cluster.md](docs/cluster.md)). GPU jobs on SLURM run the same
`.venv` inside a generic CUDA container:

```bash
cd /scratch/$USER && git clone git@github.com:agentic-learning-ai-lab/jepa-agent.git && cd jepa-agent
cp scripts/torch/env.example.sh env.sh && chmod 600 env.sh   # once; git-ignored; may hold a W&B key
$EDITOR env.sh && source env.sh                              # every cache on scratch, before the first sync
uv sync --all-extras --no-extra envs-rope
cp scripts/torch/job.example.sbatch my_run.sbatch && $EDITOR my_run.sbatch
sbatch my_run.sbatch
```

**`env.sh` is the only file you put machine-specific paths in** — container
image (pre-filled with the cluster's shared copy), dataset root, and jemalloc;
everything else is repo-relative or `$DATASET_DIR`-based.
Details: [docs/cluster.md](docs/cluster.md).

## Lifecycle

Private now → **public at first release, with full git history** (so: public-repo hygiene
from day 1, enforced by gitleaks and pre-commit). After the flip, unpublished research
continues on branches of the private `jepa-agent-dev` mirror and merges here at paper
release. Details and exact workflow: [RELEASING.md](RELEASING.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) (branching, gates, style, tests) and
[SECURITY.md](SECURITY.md) (what must never be committed) before your first PR.

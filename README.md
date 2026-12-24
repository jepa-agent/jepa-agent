<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jepa-agent/jepa-agent/main/docs/assets/icon-dark.svg">
  <img alt="jepa-agent: a robot head next to a latent-grid block" src="https://raw.githubusercontent.com/jepa-agent/jepa-agent/main/docs/assets/icon-light.svg" width="124">
</picture>

# jepa-agent

[![ci](https://github.com/jepa-agent/jepa-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/jepa-agent/jepa-agent/actions/workflows/ci.yml)

jepa-agent is a Python package of JEPA world models, planners and environments
for embodied agents, from the
[Agentic Learning AI Lab](https://agenticlearning.ai) at New York University.
It is in early development, so interfaces can change between 0.x releases. The
documentation is at [jepa-agent.org/docs](https://jepa-agent.org/docs/).

## Quickstart

On a laptop or workstation, install [uv](https://docs.astral.sh/uv/), which
provides Python 3.12, then run:

```bash
git clone https://github.com/jepa-agent/jepa-agent.git
cd jepa-agent
uv sync                      # creates .venv with the package and dev tools
uv run pre-commit install    # local gates: ruff, gitleaks, large-file blocker
uv run pytest                # unit tests (slow/gpu tiers excluded by default)
```

## Cluster jobs

On a Slurm cluster, clone the repo under `/scratch/$USER`, then run:

```bash
cp scripts/slurm/env.example.sh env.sh && chmod 600 env.sh   # once
$EDITOR env.sh     # account, GPU and CPU partitions, image and dataset directories
source env.sh
bin/ja submit --gres=gpu:1 -t 4:00:00 -- python projects/adajepa/train.py
```

`submit` pulls the image and builds the `.venv` in a short CPU job when either
is missing or out of date. Jobs read LeRobot v3.0 collections from
`DATASET_DIR`, which can point at a shared copy on your cluster or at collections
you download with `bin/ja data fetch <name>` once the venv exists. For example,
this downloads the public PushT dataset (2.3 GB):

```bash
bin/ja data fetch pusht_noise --repo jepa-agent/pusht_dinowm_noise
```

[Running on a cluster](https://github.com/jepa-agent/jepa-agent/blob/main/docs/cluster.md) covers setup, sweeps and
troubleshooting.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/jepa_agent/` | The installable library: envs, data collectors and converters, models, planning, training ([roadmap](https://github.com/jepa-agent/jepa-agent/blob/main/docs/roadmap.md)) |
| `src/jepa_agent/configs/` | Hydra configs, packaged with the library |
| `projects/` | One directory per paper: entry points and configs built on the library ([conventions](https://github.com/jepa-agent/jepa-agent/blob/main/projects/README.md)) |
| `tests/` | Unit tests, plus the `env`, `slow` and `gpu` tiers |
| `bin/` | `ja`, the command line: `submit`, `data`, `model`, `bench`, `doctor` ([reference](https://github.com/jepa-agent/jepa-agent/blob/main/docs/cli.md)) |
| `scripts/` | Repo tooling (CI, docs build, Slurm launchers, PR checks), and analysis and rendering scripts in `scripts/diagnostics/` |
| `docs/` | The documentation site |

## Contributing

Bug reports and pull requests are welcome. Before your first PR, read
[CONTRIBUTING.md](https://github.com/jepa-agent/jepa-agent/blob/main/CONTRIBUTING.md) for branching, CI, style and tests, and
[SECURITY.md](https://github.com/jepa-agent/jepa-agent/blob/main/SECURITY.md) for what must never be committed.

## License

jepa-agent is released under the [MIT License](https://github.com/jepa-agent/jepa-agent/blob/main/LICENSE).

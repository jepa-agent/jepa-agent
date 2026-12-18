# CLAUDE.md

JEPA world models, planners, and environments for embodied agents. The core stack
(models, losses, envs, data, planning, training) is in place; `docs/roadmap.md`
says what exists vs. what is planned — check it before assuming a module exists.
Architecture: `docs/design/world-model.md`, `docs/design/objectives.md`,
`docs/design/agents.md`, and `docs/design/envs.md`.

## Commands

```bash
uv sync                                          # setup (.venv + dev tools)
uv run pytest                                    # tests (slow/gpu excluded by default)
uv run ruff check --fix . && uv run ruff format .
uv run mypy
uv run pre-commit run --all-files
bin/ja submit|data|doctor                        # cluster and Hub entry point (docs/cluster.md)
```

Slurm jobs: `source env.sh`, then `bin/ja submit [sbatch options] -- python ...`;
sweeps with `--sweep`, never `sbatch` loops. Arrays run unthrottled by default;
pass `--max-parallel N` only when the array would crowd a shared quota. Never
build the venv or pull the image by hand on the cluster; `submit` does both
([docs/cluster.md](docs/cluster.md)).

## Layout

- `src/jepa_agent/` — installable src-layout package; hydra configs are packaged at
  `src/jepa_agent/configs` and composed via `pkg://jepa_agent.configs`.
- `projects/<name>/` — per-paper entry points/configs; import from `jepa_agent` only.
- `scripts/` — repo tooling (CI, docs build, Slurm launchers, PR checks), always
  committed; `scripts/diagnostics/` holds analysis and rendering for people to read,
  which nothing imports.
- A step of the data or eval pipeline (collector, converter, task generator) goes in
  `src/` with a `python -m` entry, not in `scripts/`. Collectors and converters sit
  beside their loader as `data/envs/<suite>/collect.py` / `convert.py`; the package
  `__init__` re-exports the loader, so dataset `_target_`s name the package.
- `tests/` — tiers via markers: unmarked unit, `env`, `slow`, `gpu`.

## Hard rules

- **Merge commits only** — never rebase, squash, or force-push. History is never
  rewritten.
- Never commit secrets, personal cluster paths, or files >500 KB (SECURITY.md has
  the full list). `main`'s history is public and never rewritten.
- Imports are absolute (`from jepa_agent...`); code must work from an installed
  wheel — no repo-root-relative paths.
- Dependency changes: add to the owning extra / dev group in `pyproject.toml`,
  then regenerate with `uv lock` (the `lock` CI check enforces this).
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
- PR messages follow CONTRIBUTING.md "The PR message": draft the body in a
  file, run `scripts/check_pr_message.py` on it, describe the final diff (no
  review history), and edit it when the diff changes.
- W&B settings are config-driven (`wandb.*` keys); never hardcode project names.
- On the cluster, nothing goes under `$HOME`: put checkouts, venvs and job output on
  `/scratch/$USER`; `env.sh` points every cache and the container's home there
  (`docs/cluster.md`, "Storage outside $HOME").

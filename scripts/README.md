# scripts/

Operational scripts for this repo. **Launch scripts are committed, never gitignored** —
cluster launchers (SLURM sbatch templates, workstation runners) live here so they are
versioned with the code they launch. (adajepa gitignored `*.sh` and its launchers were
lost from the release.)

| Script | Purpose |
| --- | --- |
| `setup_branch_protection.sh` | Apply/refresh branch protection on `main` (see header for usage). Re-run with `1` as the second argument once students contribute, so PRs require an approving review. |

Planned (see `docs/roadmap.md` phase 4): `torch/` SLURM launchers for the NYU Torch
cluster accounts and the lab workstation, with per-run code snapshotting.

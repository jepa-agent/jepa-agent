# projects/

This directory holds one subdirectory per paper or release, and each project's paper is public. The library in `src/jepa_agent/` holds everything reusable, and a project
directory holds only what is specific to its paper.

## Project layout

A project lives in `projects/<short-name>/`. It contains a `README.md` with the title,
authors and venue or status, a `configs/` directory that composes on the packaged
config tree, and thin entry-point scripts. It holds no library code, and cluster launchers stay in `scripts/slurm/`.

A project imports from `jepa_agent` only, **never from another project**. When two
projects need the same code, move it into `src/jepa_agent/` with a normal PR.

A project config reaches the packaged base configs through the Hydra search path.

```yaml
hydra:
  searchpath:
    - pkg://jepa_agent.configs
```

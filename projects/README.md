# projects/

One directory per paper or release. The library (`src/jepa_agent/`) holds everything
reusable; a project directory holds only what is specific to that paper.

## Conventions

- `projects/<short-name>/` contains: `README.md` (title, authors, venue/status),
  `configs/` composing on the packaged tree, and thin entry-point scripts. No
  library code; cluster launchers stay in `scripts/slurm/`.
- Projects import from `jepa_agent` only — **never from another project**. When two
  projects need the same code, promote it into `src/jepa_agent/` via a normal PR.
- Project configs reach the packaged base via:

  ```yaml
  hydra:
    searchpath:
      - pkg://jepa_agent.configs
  ```

## Unpublished work

Unpublished projects stay on `proj/<name>` branches until their paper is out. On
`main`, this directory contains released projects only.

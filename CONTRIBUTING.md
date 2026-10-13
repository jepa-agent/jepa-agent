# Contributing

## Setup

```bash
uv sync
uv run pre-commit install
```

## Branching and merging

- `main` is protected: all changes land via PR with green CI.
- Branch off `main`: `feat/<topic>`, `fix/<topic>`, or `proj/<name>` for paper projects.
- **Merge commits only — squash and rebase merges are disabled at the repo level.**
  History is never rewritten: commit hashes are permanent once public.
- Keep long-lived branches fresh with `git merge main`, never rebase.
- Never force-push a shared branch.

## Pull requests

- All six required CI checks must pass: `lint`, `types`, `test`, `test-extras`,
  `lock`, `gitleaks`; the `wheel` job also runs on every PR (it builds the wheel
  and proves it from a clean install via `scripts/ci/wheel_smoke.py`) but is not
  yet in the required list.
- Every PR needs an approving review from a code owner (`.github/CODEOWNERS`),
  who are auto-requested. Your own approval doesn't count, even as a code owner.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
  Entries from other PRs often land first. GitHub then shows a conflict, but
  `git merge origin/main` resolves `CHANGELOG.md` by itself (it is
  `merge=union` in `.gitattributes`), so merge `main` locally and push. Check
  the result for a duplicated `###` heading or a missing blank line.
  Git reads the attribute from the branch you merge into, so a branch cut
  before it landed conflicts once; adding `CHANGELOG.md merge=union` to
  `.git/info/attributes` covers every branch in that clone.

### The PR message

The message is the record of the change for someone who did not watch it
happen. It describes the diff as it is now, not how it got there; when the
diff changes, edit the message. Review discussion stays in comments.

- **Title**: one line, at most 72 characters, saying what changes. No
  sentence-ending period (a dot inside a version is fine), no issue number,
  no "WIP".
- **Summary**: two or three sentences on the problem and the outcome, then one
  bullet per change naming the file or component and what it does now, then
  `Closes #N` or `Part of #N` when there is an issue.
- **Decisions** (optional): decisions a reviewer may weigh differently,
  one bullet each with the reason.
- **Results** (when the PR adds or changes an experiment, a config or a reported
  number): what ran (config, seeds, hardware, wall time), the numbers in a table
  against the baseline they are compared with, links to the runs and artifacts,
  and the command that reproduces them. Not run yet: say so and what is pending.
- **Test plan**: what ran beyond CI, where, and the result. Commands in code
  formatting, cluster jobs by ID. If CI covers everything, say so.
- **Checklist**: the template's four top-level `- [x]` boxes, ticked; a box may carry a note.
- Other sections go between Summary and Test plan. No review history, no changelog copy, no title repeated as a
  heading, no people or dates ("the launchers now require", not who asked or
  when). Delete the template's comments; the checker rejects any HTML comment.
  Under about 40 non-blank lines; the checker warns past 40 and refuses more
  than 60.

Draft the body in a file and check it before opening or updating the PR:

```bash
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md
```

Optionally, include changed files to enable the Results warning. In Bash 4.4 or
newer, preserve each path using NUL delimiters and a quoted array:

```bash
mapfile -d '' -t changed_files < <(git diff --name-only -z origin/main...HEAD)
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md \
    --files "${changed_files[@]}"
```

The diff command lists committed changes; include any uncommitted paths in
`--files` when checking earlier. Put `--files` last: every following argument is
a literal filename, even `--help` or `--`. Quote any paths you add manually.
To check an existing PR from this checkout, use `uv run python scripts/check_pr_message.py --pr N`
(requires authenticated `gh`). Checking a local draft needs only Python's
standard library, with no GitHub access or training dependencies.

This is a local helper, **not a CI gate**. It checks title, sections, order,
nonempty content, checklist boxes, leftover comments, and length, not prose
quality. Missing issue links, 41–60 non-blank lines, and a missing Results
section when a changed path is under `projects/` or is a YAML file under
`configs/` are warnings; other findings are errors. Warnings exit successfully.
Without `--files`, the Results warning is skipped. The path heuristic includes
`.yaml` and `.yml`; reported numbers elsewhere are the author's responsibility.
Fenced examples count as content, never headings, checklist boxes, or comments.

## Style

- `ruff` is the single source of truth for lint + formatting (line length 100).
  `uv run ruff check --fix . && uv run ruff format .` before pushing.
- Type hints are encouraged, not required; `uv run mypy` must pass (lenient config).
- Imports are always absolute (`from jepa_agent...`). Code must work from an
  installed wheel — no repo-root-relative paths, no `sys.path` hacks.

## Tests

| Tier | Marker | Where it runs | Command |
| --- | --- | --- | --- |
| unit | *(none)* | CI, every PR | `uv run pytest` |
| env | `@pytest.mark.env` | CI (headless sims); self-skips if extra not installed | included in `uv run pytest` |
| slow | `@pytest.mark.slow` | nightly workflow on main; manual | `uv run pytest -m slow` |
| gpu | `@pytest.mark.gpu` | cluster only, never CI | `uv run pytest -m gpu` |

Every ported or new component lands with tests in the appropriate tier.
The nightly workflow ([.github/workflows/nightly.yml](.github/workflows/nightly.yml))
runs the slow tier and the wheel smoke on main daily, with the same extras as
`test-extras`.

## Dependencies

- Runtime deps go into the optional extra that owns them (see the planned-extras
  comment in `pyproject.toml`); dev-only tools go in the `dev` dependency group.
- Regenerate the lockfile after any dependency change: `uv lock`. The `lock` CI
  check fails the PR otherwise.

## Docs site

The site is built from `docs/` with MkDocs (`mkdocs.yml`). Pages outside `docs/`
(the root README, CHANGELOG, CONTRIBUTING, SECURITY, and the project write-ups)
are added at build time by `scripts/docs/hooks.py`, which also points links to
files outside the site at GitHub. Preview locally:

```bash
uv run --only-group docs mkdocs serve
```

Cloudflare Pages builds it with:

- Build command: `bash scripts/docs/build.sh`
- Output directory: `dist`
- Production branch: `main`

Set `JEPA_AGENT_SITE_STAGING=false` only for the public production build;
staging (the default) adds `noindex` and a `robots.txt` that blocks crawlers.

## Experiments

- **Don't edit code after launching a job** (lab wiki rule) — jobs run launch-time
  code, not queue-time code. The phase-4 launcher will snapshot code per run.
- W&B: entity `nyu-mengye-group`, always config-driven (`wandb.*` keys in the hydra
  config) — never hardcode project names in code.

## Confidentiality

Research is confidential until published. See SECURITY.md for the never-commit list —
remember that `main`'s history becomes public at first release.

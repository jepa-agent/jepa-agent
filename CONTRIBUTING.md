# Contributing

This page covers how changes reach `main`: setup, branches, pull requests, style,
tests, dependencies and the docs site.

## Setup

Install the environment and the pre-commit hooks once per clone.

```bash
uv sync
uv run pre-commit install
```

## Branches and merges

`main` is protected, and every change lands through a PR with green CI. Branch
off `main` and name the branch `feat/<topic>`, `fix/<topic>`, or `proj/<name>`
for a paper project.

The repository merges with merge commits only. Squash and rebase merges are
disabled at the repository level. History is never rewritten, because commit
hashes are permanent once public. Keep a long-lived branch current with
`git merge main`, never with a rebase, and never force-push a shared branch.

## Pull requests

A PR needs all six required CI checks to pass: `lint`, `types`, `test`,
`test-extras`, `lock` and `gitleaks`. The `wheel` job also runs on every PR but
is not in the required list. It builds the wheel and tests it from a clean
install with `scripts/ci/wheel_smoke.py`.

Every PR needs an approving review from a code owner listed in
`.github/CODEOWNERS`, and code owners are requested automatically. Your own
approval doesn't count, even if you are a code owner.

### Changelog entries

Add an entry to `CHANGELOG.md` under `[Unreleased]` for each user-visible change.
Entries from other PRs often land first, and GitHub then shows a conflict.
`CHANGELOG.md` is `merge=union` in `.gitattributes`, so `git merge origin/main`
resolves the file by itself. Merge `main` locally and push, then check the
result for a duplicated `###` heading or a missing blank line.

Git reads the attribute from the branch you merge into, so a branch cut before
the attribute landed conflicts once. Adding `CHANGELOG.md merge=union` to
`.git/info/attributes` covers every branch in that clone.

### PR message

The PR message records the change for a reader who did not watch it happen. It
describes the diff as it is now, not how it got there, so edit the message when
the diff changes. Review discussion stays in the PR comments.

- **Title**: one line of at most 72 characters that says what changes. It has no
  sentence-ending period, no issue number and no "WIP", though a dot inside a
  version is fine.
- **Summary**: two or three sentences on the problem and the outcome. Then one
  bullet per change that names the file or component and what it does now, and
  `Closes #N` or `Part of #N` at the end when there is an issue.
- **Decisions** (optional): one bullet per decision that a reviewer may weigh
  differently, with the reason.
- **Results**: required when the PR adds or changes an experiment, a config or a
  reported number. Give what ran (config, seeds, hardware, wall time), the
  numbers in a table against their baseline, links to the runs and artifacts,
  and the command that reproduces them. If nothing has run yet, say so and say
  what is pending.
- **Test plan**: what ran beyond CI, where it ran, and the result. Put commands
  in code formatting and give cluster jobs by ID, or say that CI covers
  everything.
- **Checklist**: the template's four top-level `- [x]` boxes, ticked, where each
  box may carry a note.

Other sections go between Summary and Test plan. Leave out review history,
changelog copy, the title repeated as a heading, and people or dates, so write
"the launchers now require" rather than who asked or when. Delete the template's
comments, because the checker rejects any HTML comment. Keep the body under
about 40 non-blank lines, since the checker warns past 40 and refuses more
than 60.

### PR message checker

Draft the body in a file and check it before you open or update the PR:

```bash
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md
```

To enable the Results warning, also pass the changed files with `--files`. In
Bash 4.4 or newer, NUL delimiters and a quoted array keep each path intact:

```bash
mapfile -d '' -t changed_files < <(git diff --name-only -z origin/main...HEAD)
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md \
    --files "${changed_files[@]}"
```

The diff command lists committed changes only, so add any uncommitted paths
yourself, and keep `--files` last on the command line. To check an existing PR,
run `uv run python scripts/check_pr_message.py --pr N` with an authenticated
`gh`.

The checker is a local helper and not a CI gate. It checks the message's
shape, such as its sections, checklist and length, but not its prose. A missing
issue link, 41–60 non-blank lines, and a missing Results section when the PR
touches `projects/` or a YAML config are warnings. Every other finding is an
error.

## Code style

`ruff` is the single source of truth for lint and formatting, with a line length
of 100, so run `uv run ruff check --fix . && uv run ruff format .` before you
push.

Type hints are encouraged but not required, and `uv run mypy` must pass under
its lenient config.

Imports are always absolute (`from jepa_agent...`), and code must work from an
installed wheel, so it uses no repo-root-relative paths and no `sys.path` hacks.

## Tests

| Tier | Marker | Where it runs | Command |
| --- | --- | --- | --- |
| unit | *(none)* | CI, every PR | `uv run pytest` |
| env | `@pytest.mark.env` | CI (headless sims); self-skips if extra not installed | included in `uv run pytest` |
| slow | `@pytest.mark.slow` | nightly workflow on main; manual | `uv run pytest -m slow` |
| gpu | `@pytest.mark.gpu` | cluster only, never CI | `uv run pytest -m gpu` |

Every new or ported component lands with tests in the right tier. The nightly
workflow, [.github/workflows/nightly.yml](.github/workflows/nightly.yml), runs
the slow tier and the wheel smoke test on `main` every day, with the same
extras as `test-extras`.

## Dependencies

A runtime dependency goes into the optional extra that owns it in
`pyproject.toml`, and a dev-only tool goes into the `dev` dependency group. After any
dependency change, regenerate the lockfile with `uv lock`, or the `lock` CI check
fails the PR.

## Docs site

MkDocs builds the site from `docs/` with the settings in `mkdocs.yml`, and
`scripts/docs/hooks.py` adds the pages that live outside `docs/` at build time.
These are the root README, CHANGELOG, CONTRIBUTING and SECURITY files and the
project write-ups. The hook also points links to files outside the site at
GitHub. To preview the site locally, run:

```bash
uv run --only-group docs mkdocs serve
```

Cloudflare Pages builds the site with these settings:

- Build command: `bash scripts/docs/build.sh`
- Output directory: `dist`
- Production branch: `main`

The build is a staging build by default, which adds `noindex` and a
`robots.txt` that blocks crawlers. Set `JEPA_AGENT_SITE_STAGING=false` only for
the public production build.

## Experiments

Don't edit code after launching a job. A job runs the code as it is when the
job starts, not as it was when you queued it.

W&B settings come from the `wandb.*` keys in the hydra config, and the entity is
`nyu-mengye-group`, so never hardcode project names in code.

## Confidentiality

Research is confidential until it is published, and `main`'s history becomes
public at the first release, so read the never-commit list in SECURITY.md before you
commit.

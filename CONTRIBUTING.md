# Contributing

This page covers how changes reach `main`: setup, branches, pull requests,
style, tests, dependencies and the docs site.

## Setup

Install the environment and the pre-commit hooks once per clone:

```bash
uv sync
uv run pre-commit install
```

## Branches and merges

`main` is protected, and every change lands through a PR with green CI. Branch
off `main` and name the branch `feat/<topic>`, `fix/<topic>`, or `proj/<name>`
for a paper project.

The repository merges with merge commits only, and squash and rebase merges
are disabled. History is never rewritten, because commit hashes are permanent
once public. Keep a long-lived branch current with `git merge main`, not a
rebase, and never force-push a shared branch.

## Pull requests

A PR needs six CI checks to pass: `lint`, `types`, `test`, `test-extras`,
`lock` and `gitleaks`. Two more jobs run on every PR but are not required.
`wheel` tests a clean install of the built wheel, and `docs` builds this site
and fails on a broken link or anchor.

Every PR also needs an approving review from a code owner listed in
`.github/CODEOWNERS`, who is requested automatically. Your own approval
doesn't count, even if you are a code owner.

### Changelog entries

Add an entry to `CHANGELOG.md` under `[Unreleased]` for each user-visible
change. When entries from other PRs land first, GitHub shows a conflict.
`CHANGELOG.md` is `merge=union` in `.gitattributes`, so merge `origin/main`
locally and push:

```bash
git fetch origin && git merge origin/main   # union merge keeps both sides' entries
git diff ORIG_HEAD -- CHANGELOG.md          # look for a duplicated ### heading or a missing blank line
git push
```

### The PR message

The PR message describes the diff as it is now, for a reader who did not watch
it happen. Edit it when the diff changes, and keep review discussion in the PR
comments.

- **Title**: one line of at most 72 characters that says what changes, with no
  sentence-ending period, issue number or "WIP".
- **Summary**: two or three sentences on the problem and the outcome, then one
  bullet per change naming the file or component and what it does now. End with
  `Closes #N` or `Part of #N` when there is an issue.
- **Decisions** (optional): one bullet per decision a reviewer may weigh
  differently, with the reason.
- **Results**: required when the PR adds or changes an experiment, a config or
  a reported number. Give what ran (config, seeds, hardware, wall time), the
  numbers in a table against their baseline, links to the runs and the command
  that reproduces them. If nothing has run yet, say what is pending.
- **Test plan**: what ran beyond CI, where, and the result. Put commands in code
  formatting and give cluster jobs by ID, or say that CI covers everything.
- **Checklist**: the template's four top-level `- [x]` boxes, ticked. Each box
  may carry a note.

Other sections go between Summary and Test plan. Leave out review history,
changelog copy, the title repeated as a heading, and who asked for what or
when. Delete the template's HTML comments, and keep the body under about 40
non-blank lines.

### PR message checker

Draft the body in a file and check it before you open or update the PR:

```bash
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md
gh pr create --title "describe the change" --body-file body.md   # or: gh pr edit N --body-file body.md
```

To get the Results warning, also pass the changed files with `--files`, last on
the command line, as in this example for Bash 4.4 or newer:

```bash
mapfile -d '' -t changed_files < <(git diff --name-only -z origin/main...HEAD)
uv run python scripts/check_pr_message.py --title "describe the change" --body-file body.md \
    --files "${changed_files[@]}"
```

The diff lists committed changes only, so add uncommitted paths yourself. To
check an existing PR, run `uv run python scripts/check_pr_message.py --pr N`
with an authenticated `gh`.

The checker is a local helper and not a CI gate, and it checks the message's
sections, checklist and length but not its prose. Three findings are
warnings: a missing issue link, 41 to 60 non-blank lines, and no Results
section when the PR touches `projects/` or a YAML file under `configs/`.
Everything else, including more than 60 lines or any HTML comment, is an error.

## Code style

`ruff` lints and formats with a line length of 100, so run
`uv run ruff check --fix . && uv run ruff format .` before you push. Type hints
are optional, but `uv run mypy` must pass under its lenient config.

Imports are absolute, as in `from jepa_agent...`, and code must work from an
installed wheel, with no repo-root-relative paths or `sys.path` hacks.

## Tests

| Tier | Marker | Where it runs | Command |
| --- | --- | --- | --- |
| unit | *(none)* | CI, every PR | `uv run pytest` |
| env | `@pytest.mark.env` | CI (headless sims); self-skips if extra not installed | included in `uv run pytest` |
| slow | `@pytest.mark.slow` | nightly workflow on main; manual | `uv run pytest -m slow` |
| gpu | `@pytest.mark.gpu` | cluster only, never CI | `uv run pytest -m gpu` |

Every new or ported component lands with tests in the right tier. The
[nightly workflow](.github/workflows/nightly.yml) runs the slow tier and the
wheel test on `main` every day, with the same extras as `test-extras`.

## Dependencies

Add a runtime dependency to the optional extra that owns it in
`pyproject.toml`, and a dev-only tool to the `dev` dependency group. After any
dependency change, regenerate the lockfile with `uv lock`, or the `lock` check
fails.

## Docs site

MkDocs builds the site from `docs/` with the settings in `mkdocs.yml`. At build
time, `scripts/docs/hooks.py` adds the root README, CHANGELOG, CONTRIBUTING and
SECURITY files and the project write-ups, and points links to other repo files
at GitHub. To preview the site locally, run:

```bash
uv run --only-group docs mkdocs serve
```

Cloudflare Pages builds the site with these settings:

- Build command: `bash scripts/docs/build.sh`
- Output directory: `dist`
- Production branch: `main`

The build is a staging build by default, with `noindex` and a `robots.txt`
that blocks crawlers, so set `JEPA_AGENT_SITE_STAGING=false` only for the
public production build.

## Experiments

Don't edit code after launching a job, because a job runs the code as it is
when the job starts, not when you queued it.

W&B settings come from the `wandb.*` keys in the Hydra config, with the entity
`nyu-mengye-group`, so never hardcode project names in code.

## Confidentiality

Research is confidential until it is published, and the history of `main`
becomes public at the first release, so read the never-commit list in
[SECURITY.md](SECURITY.md) before you commit.

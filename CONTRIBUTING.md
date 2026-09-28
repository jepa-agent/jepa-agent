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
  Commit hashes must stay shared with the private `-dev` mirror after the public flip
  (see RELEASING.md); rewriting history breaks that permanently.
- Keep long-lived branches fresh with `git merge main`, never rebase.
- Never force-push a shared branch.

## Pull requests

- All five CI checks must pass: `lint`, `types`, `test`, `lock`, `gitleaks`.
- Every PR needs an approving review from a code owner (`.github/CODEOWNERS`),
  who are auto-requested. Your own approval doesn't count, even as a code owner.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.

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
- **Choices to check** (optional): decisions a reviewer may weigh differently,
  one bullet each with the reason.
- **Results** (when the PR adds or changes an experiment, a config or a reported
  number): what ran (config, seeds, hardware, wall time), the numbers in a table
  against the baseline they are compared with, links to the runs and artifacts,
  and the command that reproduces them. Not run yet: say so and what is pending.
- **Test plan**: what ran beyond CI, where, and the result. Commands in code
  formatting, cluster jobs by ID. If CI covers everything, say so.
- **Checklist**: the template's four boxes, ticked; a box may carry a note.
- Other sections go between Summary and Test plan. No review history, no changelog copy, no title repeated as a
  heading, no people or dates ("the launchers now require", not who asked or
  when). Delete the template's comments; the checker rejects any HTML comment.
  Under about 40 non-blank lines; the checker warns past 40 and refuses more
  than 60.

```bash
python scripts/check_pr_message.py --title "..." --body-file body.md \
    --files $(git diff --name-only origin/main...HEAD)
```

checks the shape (sections, order, ticked boxes, title length, a Results
section when the changed files call for one) before the PR opens; `--pr N`
checks an open one and reads its file list itself. A missing issue link, a body
past 40 lines, and a missing Results section on a diff that touches `projects/`
or a `configs/*.yaml` file are warnings; everything else is an error. Without
`--files` the Results check is skipped, and it only sees paths: a reported
number elsewhere is yours to notice. It cannot judge the prose.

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
| slow | `@pytest.mark.slow` | nightly / manual | `uv run pytest -m slow` |
| gpu | `@pytest.mark.gpu` | cluster only, never CI | `uv run pytest -m gpu` |

Every ported or new component lands with tests in the appropriate tier.

## Dependencies

- Runtime deps go into the optional extra that owns them (see the planned-extras
  comment in `pyproject.toml`); dev-only tools go in the `dev` dependency group.
- Regenerate the lockfile after any dependency change: `uv lock`. The `lock` CI
  check fails the PR otherwise.

## Experiments

- **Don't edit code after launching a job** (lab wiki rule) — jobs run launch-time
  code, not queue-time code. The phase-4 launcher will snapshot code per run.
- W&B: entity `nyu-mengye-group`, always config-driven (`wandb.*` keys in the hydra
  config) — never hardcode project names in code.

## Confidentiality

Research is confidential until published. See SECURITY.md for the never-commit list —
remember that today's private history becomes public at first release.

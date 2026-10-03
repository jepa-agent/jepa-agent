# Releasing

## Versioning

- SemVer, 0.x while APIs are settling (minor = features, patch = fixes).
- Single version source: `__version__` in `src/jepa_agent/__init__.py` (hatch reads it).
- `CHANGELOG.md` follows Keep a Changelog; PRs append to `[Unreleased]`.

## Cutting a release

1. PR: bump `__version__`, move `[Unreleased]` entries under the new version heading.
2. After merge: `git tag vX.Y.Z && git push origin vX.Y.Z`, then
   `gh release create vX.Y.Z --notes-file notes.md`, where `notes.md` is the
   version's CHANGELOG section.

## Going public

This repo is never made public itself. GitHub keeps every pull request's
commits under `refs/pull/<n>/head`, including PRs from branches since deleted,
and a public repo serves them all. Unpublished research has been reviewed here,
so the public repo is a new one that receives only `main`. This repo is renamed
to `jepa-agent-dev` and stays private.

**After the flip, `main`'s history is immutable**: it is shared by both repos,
and a rewrite would split them for good. Prevention (gitleaks in pre-commit and
CI) is the real defense; the audit in step 4 is the last check.

1. **Freeze merges** (announce in the lab). Only the release-prep PRs of steps
   2 and 3 merge from here on.
2. **Editorial pass over all docs**: remove the confidential banner, check for
   unpublished project codenames, internal links, broad-permission share links.
3. **Release prep**: add `CITATION.cff`, swap the README to the public version,
   bump `__version__` and the CHANGELOG, then tag `v0.1.0` on the merged `main`
   (`git tag v0.1.0 && git push origin v0.1.0`). The GitHub Release itself is
   created on the public repo in step 9.
4. **Audit exactly what goes public**, on a fresh clone of `main` and the tag.
   Steps 7 and 9 push from this same clone.
   ```bash
   git clone --single-branch --branch main git@github.com:agentic-learning-ai-lab/jepa-agent.git audit && cd audit
   git fetch origin tag v0.1.0
   gitleaks git --no-banner --redact .
   # large objects that slipped past the hook:
   git rev-list --objects main v0.1.0 \
     | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
     | awk '$1=="blob" && $3>500000 {print $3, $4}' | sort -rn
   # commit messages: merge commits carry PR titles and branch names
   git log --format='%an %ae%n%s%n%b' main > messages.txt
   # manual greps over files and messages.txt: tokens, netids, home paths,
   # reviewer names, unpublished project codenames
   ```
5. **Rename this repo**:
   `gh repo rename jepa-agent-dev -R agentic-learning-ai-lab/jepa-agent`.
   GitHub redirects the old name to the renamed repo until a new repo takes the
   name, so clones keep working in the meantime.
6. **Repoint every clone before step 7.** Once the public repo exists, the old
   URL means the public repo, and a routine push of a research branch from an
   old clone would publish it. Every lab member, cluster checkout, agent
   worktree and automation runs:
   ```bash
   git remote set-url origin git@github.com:agentic-learning-ai-lab/jepa-agent-dev.git
   ```
   Also update anything that names the repo: CI calls to this repo's
   workflows, scripts, docs.
7. **Create the public repo and push `main` and the release tag only**, from
   the audit clone:
   ```bash
   gh repo create agentic-learning-ai-lab/jepa-agent --public
   git push git@github.com:agentic-learning-ai-lab/jepa-agent.git main v0.1.0
   ```
   Name each ref. Never `--mirror` or `--all`: they push every research branch.
8. **Set up the public repo**:
   - merge commits only, as in CONTRIBUTING:
     `gh repo edit agentic-learning-ai-lab/jepa-agent --enable-merge-commit --enable-squash-merge=false --enable-rebase-merge=false`
   - branch protection:
     `scripts/setup_branch_protection.sh agentic-learning-ai-lab/jepa-agent`
   - Actions secrets, labels, secret scanning and push protection
   - disable any workflow that cannot run there yet (for example the advisory
     review while its reusable workflow is private), so public PRs do not show
     a check that always fails

   Issues and open PRs stay on `-dev`. Re-file on the public repo the ones that
   belong there (GitHub cannot transfer an issue from a private repo to a public
   one). Issue numbers (`#76`) in old commit messages still refer to `-dev`.
9. **Publish the release** on the public repo, with the version's CHANGELOG
   section as `notes.md`:
   `gh release create v0.1.0 --repo agentic-learning-ai-lab/jepa-agent --notes-file notes.md`.
10. **Set up the sync of `dev`'s `main`** (next section; the workflow is
    #99): give its identity a bypass on `-dev`'s `main` protection for pushes
    only, and check that the first run fast-forwards.

## Two repos after the flip

The public `jepa-agent` is canonical: every change to `main`, from the lab or
outside, merges there through a reviewed PR. The private `jepa-agent-dev` holds
unpublished work, and its `main` is a copy of the public `main`. Commit hashes
are the same in both, because nothing is ever rebased or squashed.

```bash
# Everyone: clone the public repo, add the dev remote
git clone git@github.com:agentic-learning-ai-lab/jepa-agent.git && cd jepa-agent
git remote add dev git@github.com:agentic-learning-ai-lab/jepa-agent-dev.git

# Unpublished project: its branch exists ONLY on dev
git switch -c proj/<name> origin/main
git push -u dev proj/<name>          # never push proj/* to origin
# collaborate via PRs on jepa-agent-dev targeting proj/<name>

# Keep fresh with public main (merge, never rebase)
git fetch origin && git merge origin/main
```

**Syncing `dev`'s `main`.** A scheduled job in `jepa-agent-dev` fetches the
public `main` and fast-forwards its own `main`. It pushes `main` only, by name,
and fails if `dev`'s `main` has a commit the public one lacks. Nothing else
writes to `dev`'s `main`: its branch protection still requires reviewed PRs, and
only the sync's identity may bypass it to push (step 10 above). A PR merged on
`dev`'s `main` would add a commit the public repo lacks and stop the sync.

**Landing work in the public `main`.** The repos are not forks of each other,
so a PR cannot go from `dev` to the public repo: push a branch to the public
repo and open the PR there. Everything reachable from that branch becomes
public, every intermediate commit included. Two cases:

- **A whole project, at paper release**: its full history can go out, so push
  the project branch itself.
  ```bash
  git push origin proj/<name>
  gh pr create --repo agentic-learning-ai-lab/jepa-agent --base main --head proj/<name>
  ```
- **A finished piece of a project that is still unpublished** (an env, a
  planner, a tool): start a fresh branch from the public `main` and copy over
  only that piece, as new commits. Never merge the project branch into it.
  ```bash
  git fetch origin && git switch -c land/<piece> origin/main
  git checkout proj/<name> -- <paths>   # or cherry-pick the piece's commits
  git commit
  git push origin land/<piece>
  gh pr create --repo agentic-learning-ai-lab/jepa-agent --base main --head land/<piece>
  ```
  Before pushing, check what would go out: `git log origin/main..land/<piece>`
  lists every commit that becomes public.

Either PR merges with a merge commit. After the sync brings it to `dev`'s
`main`, the project branch merges `main` back in; the copied piece then appears
on both sides, which merges cleanly when the files match.

# Releasing

## Versioning

- SemVer, 0.x while APIs are settling (minor = features, patch = fixes).
- Single version source: `__version__` in `src/jepa_agent/__init__.py` (hatch reads it).
- `CHANGELOG.md` follows Keep a Changelog; PRs append to `[Unreleased]`.

## Cutting a release

1. PR: bump `__version__`, move `[Unreleased]` entries under the new version heading.
2. After merge, push the tag and create the GitHub release with the version's CHANGELOG section as notes. Pushing the tag starts `.github/workflows/release.yml`, which checks that the tagged commit is on `main`, builds the package and waits for a maintainer to approve the publish to PyPI. Before approving, check that the run's commit is the release commit on `main`:
   ```bash
   V=0.1.0   # the version being released
   git switch main && git pull --ff-only
   git tag "v$V" && git push origin "v$V"
   awk -v v="$V" 'index($0, "## [" v "]") == 1 {f=1; next} /^## \[/ {f=0} f' CHANGELOG.md > notes.md
   test -s notes.md && gh release create "v$V" --notes-file notes.md
   ```

One-time setup, in this order:

1. In the GitHub repo settings, create the `pypi` environment with a maintainer as required reviewer, deploying only from `v*` tags.
2. Add a trusted publisher on `pypi.org` for `jepa-agent/jepa-agent`, workflow `release.yml`, environment `pypi`.

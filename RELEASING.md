# Releasing

## Versioning

- SemVer, 0.x while APIs are settling (minor = features, patch = fixes).
- Single version source: `__version__` in `src/jepa_agent/__init__.py` (hatch reads it).
- `CHANGELOG.md` follows Keep a Changelog; PRs append to `[Unreleased]`.

## Cutting a release

1. PR: bump `__version__`, move `[Unreleased]` entries under the new version heading.
2. After merge, push the tag and create the GitHub release with the version's CHANGELOG section as notes. Pushing the tag publishes to PyPI through `.github/workflows/release.yml`:
   ```bash
   V=0.1.0   # the version being released
   git tag "v$V" && git push origin "v$V"
   awk -v v="$V" 'index($0, "## [" v "]") == 1 {f=1; next} /^## \[/ {f=0} f' CHANGELOG.md > notes.md
   test -s notes.md && gh release create "v$V" --notes-file notes.md
   ```

One-time setup: add a trusted publisher on `pypi.org` for `jepa-agent/jepa-agent`, workflow `release.yml`, environment `pypi`.

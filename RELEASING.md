# Releasing

## Versioning

- SemVer, 0.x while APIs are settling (minor = features, patch = fixes).
- Single version source: `__version__` in `src/jepa_agent/__init__.py` (hatch reads it).
- `CHANGELOG.md` follows Keep a Changelog; PRs append to `[Unreleased]`.

## Cutting a release

1. PR: bump `__version__`, move `[Unreleased]` entries under the new version heading.
2. After merge, tag and publish with the version's CHANGELOG section as notes:
   ```bash
   git tag vX.Y.Z && git push origin vX.Y.Z
   awk '/^## \[X.Y.Z\]/{f=1; next} /^## \[/{f=0} f' CHANGELOG.md > notes.md
   gh release create vX.Y.Z --notes-file notes.md
   ```

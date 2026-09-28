"""Collections on the Hugging Face Hub: resolving, fetching, publishing.

``data_path`` in a dataset config is a local directory or a Hub reference,
``hf://<org>/<name>[@<revision>]``. :func:`resolve_data_path` turns either
into a local directory, the Hub one through ``snapshot_download`` into the
standard cache, so a loader opens files without knowing which it was given.
Configs pin a tag; the commit it resolved to is logged so a run's record
names its data exactly (docs/design/datasets.md, "Hugging Face Hub").

A collection ``<name>`` is the dataset repo
``agentic-learning-ai-lab/jepa-agent-<name>`` (``--repo`` overrides).
``checksums.sha256`` travels with it: one ``sha256sum`` line per file,
written by ``push`` before upload and verified by ``fetch`` after download.
The CLI is ``python -m jepa_agent.hub`` (``scripts/fetch_data.py`` wraps it).
This module imports no torch, so it works from a core install.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# -- where a collection's files come from ----------------------------------------

HF_PREFIX = "hf://"
CHECKSUMS = "checksums.sha256"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class HubRef:
    """A dataset repo on the Hub and, optionally, the revision to read."""

    repo_id: str
    revision: str | None = None

    @classmethod
    def parse(cls, path: str) -> "HubRef":
        if not path.startswith(HF_PREFIX):
            raise ValueError(f"not a Hub path: {path!r}")
        body = path[len(HF_PREFIX) :]
        repo_id, _, revision = body.partition("@")
        if repo_id.count("/") != 1 or not all(repo_id.split("/")):
            raise ValueError(f"expected hf://<org>/<name>[@<revision>], got {path!r}")
        return cls(repo_id, revision or None)

    def __str__(self) -> str:
        return HF_PREFIX + self.repo_id + (f"@{self.revision}" if self.revision else "")


def is_hub_path(path: str | Path) -> bool:
    return str(path).startswith(HF_PREFIX)


def resolve_data_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the Hub snapshot it names."""
    if not is_hub_path(path):
        return Path(path)
    ref = HubRef.parse(str(path))
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(ref.repo_id, repo_type="dataset", revision=ref.revision))
    # the cache lays snapshots out by commit hash, so the directory names the revision
    log.info("Resolved %s to %s (commit %s)", ref, local, local.name)
    return local


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _listed_files(root: Path) -> list[Path]:
    """Every regular file under ``root``, hidden entries and the checksum file excluded."""
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if (
            p.is_file()
            and not any(part.startswith(".") for part in rel.parts)
            and rel.name != CHECKSUMS
        ):
            files.append(rel)
    return files


def write_checksums(root: Path) -> Path:
    """Write ``checksums.sha256`` for every file under ``root``; returns its path."""
    root = Path(root)
    lines = [f"{sha256_file(root / rel)}  {rel.as_posix()}\n" for rel in _listed_files(root)]
    if not lines:
        raise ValueError(f"nothing to checksum under {root}")
    out = root / CHECKSUMS
    out.write_text("".join(lines))
    return out


def read_checksums(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` from ``root/checksums.sha256``."""
    text = (Path(root) / CHECKSUMS).read_text()
    entries = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if len(digest) != 64 or not rel:
            raise ValueError(f"malformed checksum line: {line!r}")
        entries[rel] = digest
    return entries


def verify_checksums(root: Path) -> list[str]:
    """Problems with the files ``checksums.sha256`` lists under ``root``: missing
    or altered files, as messages. Empty means every listed file matches. Files
    the list does not mention (the dataset card, cache entries) are not errors."""
    root = Path(root)
    problems = []
    for rel, digest in read_checksums(root).items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(path) != digest:
            problems.append(f"altered: {rel}")
    return problems


# -- fetch and publish -------------------------------------------------------------

ORG = "agentic-learning-ai-lab"
PREFIX = "jepa-agent-"


def repo_id(name: str, org: str = ORG) -> str:
    return f"{org}/{PREFIX}{name}"


def fetch(name: str, dest: Path, revision: str | None = None, repo: str | None = None) -> Path:
    """Download the collection into ``dest/<name>`` and verify its checksums."""
    from huggingface_hub import snapshot_download

    target = Path(dest) / name
    rid = repo or repo_id(name)
    snapshot_download(rid, repo_type="dataset", revision=revision, local_dir=target)
    if not (target / CHECKSUMS).is_file():
        log.warning("%s has no %s; nothing to verify", rid, CHECKSUMS)
        return target
    problems = verify_checksums(target)
    if problems:
        raise RuntimeError(f"{rid} at {target} failed verification:\n  " + "\n  ".join(problems))
    log.info("Fetched %s to %s, checksums verified", rid, target)
    return target


def dataset_card(name: str, license_id: str, rid: str, manifest: dict | None) -> str:
    """The card the Hub shows: front matter it indexes, then what a reader needs."""
    front = f"---\nlicense: {license_id}\ntags:\n- jepa-agent\npretty_name: {name}\n---\n"
    body = [
        f"# {name}",
        "",
        "A [jepa-agent](https://github.com/agentic-learning-ai-lab/jepa-agent) collection.",
    ]
    if manifest:
        env = manifest.get("env_name")
        schema = manifest.get("schema_version")
        if env:
            body.append(f"Environment: `{env}`.")
        if schema is not None:
            body.append(f"Layout: collection schema {schema} (`manifest.json` describes it).")
    body += [
        "",
        "Load it by setting `data_path: hf://" + rid + "@<revision>` in a dataset config, or fetch",
        f"a local copy with `python -m jepa_agent.hub fetch {name}`. `{CHECKSUMS}` lists",
        "every file; fetch verifies it.",
        "",
    ]
    return front + "\n".join(body)


def push(
    src: Path,
    name: str,
    license_id: str,
    repo: str | None = None,
    private: bool = True,
    message: str | None = None,
) -> str:
    """Checksum, card, and upload ``src`` as the collection ``name``; returns the commit."""
    from huggingface_hub import HfApi

    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError(src)
    rid = repo or repo_id(name)
    write_checksums(src)
    card = src / "README.md"
    if not card.exists():
        manifest_path = src / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        card.write_text(dataset_card(name, license_id, rid, manifest))
    api = HfApi()
    api.create_repo(rid, repo_type="dataset", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(src),
        repo_id=rid,
        repo_type="dataset",
        commit_message=message or f"{name}: upload",
    )
    log.info("Pushed %s to %s (%s)", src, rid, info.oid)
    return str(info.oid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa_agent.hub", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download collections into $DATASET_DIR/<name> and verify")
    p.add_argument("names", nargs="+")
    p.add_argument("--dest", type=Path, default=None, help="defaults to $DATASET_DIR")
    p.add_argument("--revision", default=None, help="tag or commit; default is the latest")
    p.add_argument("--repo", default=None, help="repo id, when it is not <org>/jepa-agent-<name>")

    p = sub.add_parser("verify", help="check a local collection against its checksums")
    p.add_argument("dir", type=Path)

    p = sub.add_parser("checksum", help="write checksums.sha256 for a local collection")
    p.add_argument("dir", type=Path)

    p = sub.add_parser("push", help="checksum, add a card, and upload a local collection")
    p.add_argument("dir", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--license", required=True, dest="license_id", help="SPDX id, e.g. cc-by-4.0")
    p.add_argument("--repo", default=None)
    p.add_argument("--public", action="store_true", help="create the repo public (default private)")
    p.add_argument("--message", default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "fetch":
        dest = args.dest or (
            Path(os.environ["DATASET_DIR"]) if os.environ.get("DATASET_DIR") else None
        )
        if dest is None:
            parser.error("set DATASET_DIR or pass --dest")
        if args.repo and len(args.names) != 1:
            parser.error("--repo applies to exactly one name")
        for name in args.names:
            fetch(name, dest, revision=args.revision, repo=args.repo)
        return 0
    if args.command == "verify":
        problems = verify_checksums(args.dir)
        for problem in problems:
            print(problem)
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if args.command == "checksum":
        print(write_checksums(args.dir))
        return 0
    if args.command == "push":
        print(push(args.dir, args.name, args.license_id, args.repo, not args.public, args.message))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

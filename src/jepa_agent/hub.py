"""Collections on the Hugging Face Hub: resolving, fetching, publishing.

``data_path`` in a dataset config is a local directory or a Hub reference,
``hf://<org>/<name>[@<revision>]``. :func:`resolve_data_path` turns either
into a local directory, the Hub one through ``snapshot_download`` into the
standard cache, so a loader opens files without knowing which it was given.
Configs pin a tag, which can move; the commit the run actually trained on is
the snapshot's, and :func:`dataset_provenance` records it so a run's record
names its data exactly (docs/design/datasets.md, "Hugging Face Hub").

A collection ``<name>`` is the dataset repo
``agentic-learning-ai-lab/jepa-agent-<name>`` (``--repo`` overrides).
``checksums.sha256`` travels with it: one ``sha256sum`` line per data file,
written by ``push`` before upload and verified by ``fetch`` after download.
The CLI is ``python -m jepa_agent.hub`` (``scripts/fetch_data.py`` wraps it).
This module imports no torch, so it works from a core install.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

# -- where a collection's files come from ----------------------------------------

HF_PREFIX = "hf://"
CHECKSUMS = "checksums.sha256"
CARD = "README.md"  # the dataset card, edited on the Hub, so never checksummed
FETCH_RECORD = ".jepa-agent-fetch.json"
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
        repo_id, at, revision = body.partition("@")
        if repo_id.count("/") != 1 or not all(repo_id.split("/")):
            raise ValueError(f"expected hf://<org>/<name>[@<revision>], got {path!r}")
        if at and (not revision or revision.endswith("/")):
            raise ValueError(f"empty or malformed revision in {path!r}")
        return cls(repo_id, revision or None)

    def __str__(self) -> str:
        return HF_PREFIX + self.repo_id + (f"@{self.revision}" if self.revision else "")


def is_hub_path(path: str | Path) -> bool:
    return str(path).startswith(HF_PREFIX)


def resolve_data_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the Hub snapshot it names.
    Loaders call this once on the root before joining split subdirectories."""
    if not is_hub_path(path):
        return Path(path)
    ref = HubRef.parse(str(path))
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(ref.repo_id, repo_type="dataset", revision=ref.revision))
    # the cache lays snapshots out by commit hash, so the directory names the revision
    log.info("Resolved %s to %s (commit %s)", ref, local, local.name)
    return local


def pin_data_path(path: str | Path) -> str:
    """``path`` pinned to an immutable revision: an ``hf://`` reference is
    resolved and returned as ``hf://<repo>@<commit>`` (unchanged when the commit
    cannot be read from the snapshot); a local path is returned as is."""
    text = str(path)
    if not is_hub_path(text):
        return text
    commit = _snapshot_commit(resolve_data_path(text))
    return str(HubRef(HubRef.parse(text).repo_id, commit)) if commit else text


def _snapshot_commit(resolved: Path) -> str | None:
    """The commit a resolved Hub snapshot holds: the cache lays snapshots out
    as ``snapshots/<commit>``, so the directory's own name is the revision."""
    if resolved.parent.name != "snapshots":
        return None
    return resolved.name or None


def dataset_provenance(
    data_path: str | Path | None, *, resolved: Path | None = None
) -> dict[str, str] | None:
    """What a run's record can say about the data at ``data_path``, when there is any.

    A Hub reference names its repo and revision, and — when ``resolved`` is the
    snapshot :func:`resolve_data_path` returned for it — the commit that
    snapshot is, so a movable tag still names the exact data; a fetched
    collection carries its fetch record (repo, revision, commit) in
    ``.jepa-agent-fetch.json``; a plain local directory is named by its path
    alone. ``None`` when there is no ``data_path`` at all.
    """
    if data_path is None:
        return None
    text = str(data_path)
    provenance = {"path": text}
    if is_hub_path(text):
        ref = HubRef.parse(text)
        provenance["repo"] = ref.repo_id
        if ref.revision:
            provenance["revision"] = ref.revision
        if resolved is not None:
            commit = _snapshot_commit(Path(resolved))
            if commit:
                provenance["commit"] = commit
        return provenance
    record_path = Path(text) / FETCH_RECORD
    if record_path.is_file():
        # provenance is never fatal: an unreadable record counts as absent
        try:
            record = json.loads(record_path.read_text())
            if not isinstance(record, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as err:
            log.warning("Unreadable %s in %s (%s); treated as absent", FETCH_RECORD, text, err)
            record = {}
        for key in ("repo", "revision", "commit"):
            if record.get(key):
                provenance[key] = str(record[key])
    return provenance


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _check_rel(rel: str) -> None:
    """A checksum entry names a POSIX path inside the collection: relative, no parent or
    empty segment, no backslash, no drive letter. The writer and the reader both apply
    this, so a list the writer produces is one the reader accepts."""
    parts = rel.split("/")
    rooted = rel.startswith("/") or re.match(r"[A-Za-z]:", rel) is not None
    if "\\" in rel or rooted or ".." in parts or "" in parts:
        raise ValueError(f"checksum path escapes the collection: {rel!r}")
    if any(ch in rel for ch in "\n\r\0"):  # one line per file, so a line break cannot be in a name
        raise ValueError(f"checksum path has a control character: {rel!r}")


def _check_name(name: str) -> None:
    """A collection name is one path segment: it names ``dest/<name>`` and the repo."""
    if not name or name != name.strip() or name.startswith(".") or "/" in name or "\\" in name:
        raise ValueError(f"collection name must be a single path segment, got {name!r}")


def _listed_files(root: Path) -> list[Path]:
    """Every regular file under ``root``, hidden entries, the root checksum file and the
    root card excluded (the card is edited on the Hub). A file that resolves outside
    ``root`` through a symlink, a symlinked directory (which neither this walk nor the
    upload descends into), or a name the checksum format cannot carry is an error rather
    than a silent omission."""
    files = []
    inside = root.resolve()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_symlink() and p.is_dir():
            raise ValueError(f"symlinked directory in the collection: {rel.as_posix()!r}")
        hidden = any(part.startswith(".") for part in rel.parts)
        if p.is_file() and not hidden and rel not in (Path(CHECKSUMS), Path(CARD)):
            _check_rel(rel.as_posix())
            try:
                resolved = p.resolve()
            except (OSError, RuntimeError) as err:  # a symlink loop, an unreadable parent
                raise ValueError(f"unresolvable file: {rel.as_posix()!r} ({err})") from err
            if not resolved.is_relative_to(inside):
                raise ValueError(f"symlink leaves the collection: {rel.as_posix()!r}")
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
        _check_rel(rel)
        if rel in entries:  # sha256sum -c would check both lines; one digest per file
            raise ValueError(f"duplicate checksum entry: {rel!r}")
        entries[rel] = digest
    return entries


def verify_checksums(root: Path) -> list[str]:
    """Problems with the collection under ``root`` against its ``checksums.sha256``:
    an empty list, missing, altered or unlisted files, as messages. Empty means every
    listed file matches and nothing else is there. The dataset card, the fetch record
    and hidden entries (cache directories) are not listed and not errors."""
    root = Path(root)
    entries = read_checksums(root)
    if not entries:
        return [f"{CHECKSUMS} lists no files"]
    problems = []
    inside = root.resolve()
    for rel, digest in entries.items():
        path = root / rel
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as err:  # a symlink loop, an unreadable parent
            problems.append(f"unresolvable: {rel} ({getattr(err, 'strerror', None) or err})")
            continue
        if not resolved.is_relative_to(inside):  # a symlink out, or a dangling one
            raise ValueError(f"checksum path escapes the collection: {rel!r}")
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(path) != digest:
            problems.append(f"altered: {rel}")
    for p in sorted(root.rglob("*")):
        rel_path = p.relative_to(root)
        if p.is_symlink() and p.is_dir():  # a door out of the collection no list covers
            problems.append(f"symlinked directory: {rel_path.as_posix()}")
            continue
        hidden = any(part.startswith(".") for part in rel_path.parts)
        skip = hidden or rel_path in (Path(CHECKSUMS), Path(CARD), Path(FETCH_RECORD))
        if p.is_file() and not skip and rel_path.as_posix() not in entries:
            problems.append(f"unlisted: {rel_path.as_posix()}")
    return problems


# -- fetch and publish -------------------------------------------------------------

ORG = "agentic-learning-ai-lab"
PREFIX = "jepa-agent-"


def repo_id(name: str, org: str = ORG) -> str:
    return f"{org}/{PREFIX}{name}"


def commit_of(rid: str, revision: str | None) -> str:
    """The commit the revision names, as the Hub says. Raises when the Hub
    cannot be asked — offline, no access, a revision the repo does not have —
    so a caller that needs the commit can refuse."""
    from huggingface_hub import HfApi

    return str(HfApi().dataset_info(rid, revision=revision).sha)


def fetch(
    name: str,
    dest: Path,
    revision: str | None = None,
    repo: str | None = None,
    *,
    require_checksums: bool = True,
) -> Path:
    """Download the collection into ``dest/<name>``, verified, replacing any copy there.

    The download lands in a staging directory next to the destination and is
    verified against its ``checksums.sha256`` before it replaces the old copy,
    so an interrupted or corrupt download never leaves a half-updated
    collection, and files the new revision dropped do not linger. The
    revision's commit is recorded in ``.jepa-agent-fetch.json``."""
    from huggingface_hub import snapshot_download

    _check_name(name)
    dest = Path(dest)
    target = dest / name
    stage = dest / f".{name}.partial"
    rid = repo or repo_id(name)
    if stage.exists():
        shutil.rmtree(stage)
    dest.mkdir(parents=True, exist_ok=True)
    commit: str | None
    try:
        commit = commit_of(rid, revision)
    except Exception as err:  # offline or no access: the fetch itself still verified
        log.warning("Could not record the commit of %s: %s", rid, err)
        commit = None
    try:
        # download the commit the revision named at this moment, so the record and the
        # files agree even when an unpinned revision advances meanwhile
        snapshot_download(rid, repo_type="dataset", revision=commit or revision, local_dir=stage)
        if (stage / CHECKSUMS).is_file():
            problems = verify_checksums(stage)
            if problems:
                raise RuntimeError(f"{rid} failed verification:\n  " + "\n  ".join(problems))
        elif require_checksums:
            raise RuntimeError(
                f"{rid} has no {CHECKSUMS}; pass --allow-unverified to fetch it anyway"
            )
        else:
            log.warning("%s has no %s; nothing to verify", rid, CHECKSUMS)
        record = {
            "repo": rid,
            "revision": revision,
            "commit": commit,
            "fetched": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (stage / FETCH_RECORD).write_text(json.dumps(record, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    replaced = dest / f".{name}.replaced"
    if replaced.exists():
        shutil.rmtree(replaced)
    if target.exists():
        target.rename(replaced)
    stage.rename(target)
    shutil.rmtree(replaced, ignore_errors=True)
    log.info("Fetched %s to %s (commit %s)", rid, target, record["commit"])
    return target


def _check_license(license_id: str) -> None:
    """An SPDX identifier goes into the card's YAML front matter verbatim, so it must
    be one token of identifier characters (``mit``, ``cc-by-4.0``, ``apache-2.0``)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+-]*", license_id):
        raise ValueError(f"license must be an SPDX identifier, got {license_id!r}")


def dataset_card(name: str, license_id: str, rid: str, manifest: dict | None) -> str:
    """The card the Hub shows: front matter it indexes, then what a reader needs."""
    _check_license(license_id)
    front = f"---\nlicense: {license_id}\ntags:\n- jepa-agent\npretty_name: {name}\n---\n"
    repo_url = "https://github.com/agentic-learning-ai-lab/jepa-agent"
    body = [f"# {name}", "", f"A [jepa-agent]({repo_url}) collection."]
    if manifest:
        env = manifest.get("env_name")
        schema = manifest.get("schema_version")
        if env:
            body.append(f"Environment: `{env}`.")
        if schema is not None:
            body.append(f"Layout: collection schema {schema} (`manifest.json` describes it).")
    fetch_cmd = f"python -m jepa_agent.hub fetch {name}"
    if rid != repo_id(name):
        fetch_cmd += f" --repo {rid}"
    body += [
        "",
        f"Load it by setting `data_path: hf://{rid}@<revision>` in a dataset config, or fetch",
        f"a local copy with `{fetch_cmd}`. `{CHECKSUMS}` lists every data file; fetch",
        "verifies it.",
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
    """Checksum, card, and upload ``src`` as the collection ``name``; returns the commit.

    A repo that already exists keeps its visibility, so a public one is refused
    unless ``private=False`` says that is intended."""
    _check_name(name)  # what fetch will accept later
    _check_license(license_id)  # before any upload, card or not
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError(src)
    rid = repo or repo_id(name)
    api = HfApi()
    try:
        existing = api.dataset_info(rid)
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and private and getattr(existing, "private", None) is False:
        raise RuntimeError(f"{rid} exists and is public; pass --public to upload to it")
    write_checksums(src)
    card = src / CARD
    if not card.exists():
        manifest_path = src / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        card.write_text(dataset_card(name, license_id, rid, manifest))
    if existing is None:
        api.create_repo(rid, repo_type="dataset", private=private)
    # what the collection holds now, as the fetch will verify it: the listed files, the
    # list and the card. Hidden entries are never uploaded, and a remote file that is
    # no longer here is deleted, or the next fetch would refuse it as unlisted.
    keep = {rel.as_posix() for rel in _listed_files(src)} | {CHECKSUMS, CARD}
    remote = set() if existing is None else set(api.list_repo_files(rid, repo_type="dataset"))
    stale = sorted(f for f in remote if f not in keep and not f.startswith("."))
    info = api.upload_folder(
        folder_path=str(src),
        repo_id=rid,
        repo_type="dataset",
        commit_message=message or f"{name}: upload",
        ignore_patterns=[".*", "**/.*"],
        delete_patterns=stale or None,
    )
    log.info("Pushed %s to %s (%s)", src, rid, info.oid)
    return str(info.oid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa_agent.hub", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download collections into $DATASET_DIR/<name>, verified")
    p.add_argument("names", nargs="+")
    p.add_argument("--dest", type=Path, default=None, help="defaults to $DATASET_DIR, else data/")
    p.add_argument("--revision", default=None, help="tag or commit; default is the latest")
    p.add_argument("--repo", default=None, help="repo id, when it is not <org>/jepa-agent-<name>")
    p.add_argument(
        "--allow-unverified", action="store_true", help=f"accept a repo without {CHECKSUMS}"
    )

    p = sub.add_parser("verify", help="check a local collection against its checksums")
    p.add_argument("dir", type=Path)

    p = sub.add_parser("checksum", help="write checksums.sha256 for a local collection")
    p.add_argument("dir", type=Path)

    p = sub.add_parser("push", help="checksum, add a card, and upload a local collection")
    p.add_argument("dir", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--license", required=True, dest="license_id", help="SPDX id, e.g. cc-by-4.0")
    p.add_argument("--repo", default=None)
    p.add_argument("--public", action="store_true", help="a public repo (default: private)")
    p.add_argument("--message", default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "fetch":
        # the configs read ${oc.env:DATASET_DIR,data}, so the fetch lands where they look
        dest = args.dest or Path(os.environ.get("DATASET_DIR", "data"))
        if args.repo and len(args.names) != 1:
            parser.error("--repo applies to exactly one name")
        for name in args.names:
            fetch(
                name,
                dest,
                revision=args.revision,
                repo=args.repo,
                require_checksums=not args.allow_unverified,
            )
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

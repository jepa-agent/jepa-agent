"""Collections and exported models on the Hugging Face Hub.

``data_path`` in a dataset config is a local directory or a Hub reference,
``hf://<org>/<name>[@<revision>][/<folder>]``. :func:`resolve_data_path` turns
either into a local directory, the Hub one through ``snapshot_download`` into
the standard cache, so a loader opens files without knowing which it was
given. A folder names one collection inside a repo that holds several (the
benchmark repo keeps one per environment); only that folder is downloaded.
Configs pin a tag, which can move; the commit the run actually trained on is
the snapshot's, and :func:`dataset_provenance` records it so a run's record
names its data exactly (docs/design/datasets.md, "Hugging Face Hub").

A collection ``<name>`` is the dataset repo ``jepa-agent/<name>``
(``--repo`` overrides).
``checksums.sha256`` travels with it: one ``sha256sum`` line per data file,
written by ``push`` before upload and verified by ``fetch`` after download.

An exported model (``jepa_agent.models.export``: ``model.safetensors`` +
``config.json``) publishes the same way, as the model repo
``jepa-agent/<name>``: :func:`push_model` copies the export into a staging
directory only that push owns, verifies that copy, and uploads it with a card
generated from the ``config.json`` it rebuilds out of an allowlist of
validated fields — three files, none of them able to name a
local path or carry a credential; :func:`fetch_model` downloads a snapshot
and verifies it, and ``load_jepa_wm`` resolves an ``hf://`` reference
through :func:`resolve_model_path` under the same check. What a model config
may build is checked the same way on both sides (:func:`check_model_config`,
one helper for push and load alike): every ``_target_`` inside the
``jepa_agent.`` package, no hydra interpolation, so a ``config.json`` changed
on the Hub cannot name code to run. The CLI is
``python -m jepa_agent.hub`` (``bin/ja data`` wraps it).
This module imports no torch, so it works from a core install.
"""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

log = logging.getLogger(__name__)

# -- where a collection's files come from ----------------------------------------

HF_PREFIX = "hf://"
CHECKSUMS = "checksums.sha256"
CARD = "README.md"  # the dataset card, edited on the Hub, so never checksummed
FETCH_RECORD = ".jepa-agent-fetch.json"
# what snapshot_download writes into a download besides the repo's files
_DOWNLOAD_FILES = (".gitattributes", ".cache")
# the two files of an export directory (jepa_agent.models.export writes them);
# hub.py owns the names so it can validate one without importing torch
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
# the one export format this module publishes; jepa_agent.models.export writes
# it, and a config recording any other refuses the push and the load alike
EXPORT_FORMAT_VERSION = 1
# the normalization statistics an export's config.json carries, as six named
# lists (jepa_agent.data.stats builds the tensors); hub.py validates them alone
NORM_STATS_KEYS = (
    "action_mean",
    "action_std",
    "state_mean",
    "state_std",
    "proprio_mean",
    "proprio_std",
)
_CHUNK = 1 << 20


@dataclass(frozen=True)
class HubRef:
    """A dataset repo on the Hub and, optionally, the revision to read and the
    folder inside the repo that holds the collection:
    ``hf://<org>/<name>[@<revision>][/<folder>]``. The revision is a commit,
    tag or branch name without ``/``."""

    repo_id: str
    revision: str | None = None
    folder: str | None = None

    @classmethod
    def parse(cls, path: str) -> "HubRef":
        if not path.startswith(HF_PREFIX):
            raise ValueError(f"not a Hub path: {path!r}")
        body = path[len(HF_PREFIX) :]
        org, _, rest = body.partition("/")
        head, slash, folder = rest.partition("/")
        name, at, revision = head.partition("@")
        if not org or not name or "@" in org:
            raise ValueError(f"expected hf://<org>/<name>[@<revision>][/<folder>], got {path!r}")
        if at and not revision:
            raise ValueError(f"empty or malformed revision in {path!r}")
        if revision == "refs":  # `@refs/pr/1` split at the revision's own slash
            raise ValueError(
                f"a revision with a slash (refs/..., refs/pr/N) is not supported in {path!r}; "
                "name its commit instead"
            )
        if not slash:
            return cls(f"{org}/{name}", revision or None)
        if not folder:
            raise ValueError(
                f"empty or malformed revision in {path!r}" if at else f"empty folder in {path!r}"
            )
        parts = PurePosixPath(folder)
        if parts.is_absolute() or ".." in parts.parts or "@" in folder:
            raise ValueError(f"the folder must be a relative path inside the repo, got {path!r}")
        return cls(f"{org}/{name}", revision or None, parts.as_posix())

    def __str__(self) -> str:
        revision = f"@{self.revision}" if self.revision else ""
        folder = f"/{self.folder}" if self.folder else ""
        return HF_PREFIX + self.repo_id + revision + folder


def is_hub_path(path: str | Path) -> bool:
    return str(path).startswith(HF_PREFIX)


def _download_snapshot(ref: HubRef, repo_type: str) -> Path:
    from huggingface_hub import snapshot_download

    if ref.folder:  # a folder downloads alone, not the other collections beside it
        snapshot = snapshot_download(
            ref.repo_id,
            repo_type=repo_type,
            revision=ref.revision,
            allow_patterns=[f"{ref.folder}/*"],
        )
    else:
        snapshot = snapshot_download(ref.repo_id, repo_type=repo_type, revision=ref.revision)
    local = Path(snapshot)
    # the cache lays snapshots out by commit hash, so the directory names the revision
    log.info("Resolved %s to %s (commit %s)", ref, local, local.name)
    return local / ref.folder if ref.folder else local


def resolve_data_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the dataset snapshot it names.
    Loaders call this once on the root before joining split subdirectories."""
    if not is_hub_path(path):
        return Path(path)
    return _download_snapshot(HubRef.parse(str(path)), "dataset")


def resolve_hub_file(path: str | Path) -> Path:
    """A local file for ``path``: itself, or ``hf://<org>/<name>[@<revision>]/<file>``,
    one file of a dataset repo, fetched on its own rather than with the whole
    snapshot. The revision is a commit, tag or branch name without ``/``; the file
    part is a relative path inside the repo."""
    text = str(path)
    if not is_hub_path(text):
        return Path(path)
    body = text[len(HF_PREFIX) :]
    parts = body.split("/", 2)
    if len(parts) < 3 or not parts[2]:
        raise ValueError(f"expected hf://<org>/<name>[@<revision>]/<file>, got {path!r}")
    ref = HubRef.parse(HF_PREFIX + parts[0] + "/" + parts[1])
    file = PurePosixPath(parts[2])
    if file.is_absolute() or ".." in file.parts:
        raise ValueError(f"the file part must be a relative path inside the repo, got {parts[2]!r}")
    from huggingface_hub import hf_hub_download

    local = Path(
        hf_hub_download(ref.repo_id, filename=str(file), repo_type="dataset", revision=ref.revision)
    )
    log.info("Resolved %s to %s", path, local)
    return local


def split_model_path(path: str | Path) -> tuple[HubRef, str | None]:
    """The repo and, when the path names one, the folder of a model inside it:
    ``hf://<org>/<name>[@<revision>][/<folder>]``. A repo that holds several
    models keeps each in its own folder."""
    text = str(path)
    parts = text[len(HF_PREFIX) :].split("/", 2) if is_hub_path(text) else []
    ref = HubRef.parse(HF_PREFIX + "/".join(parts[:2]))
    if len(parts) < 3:
        return ref, None
    folder = PurePosixPath(parts[2])
    if not parts[2] or folder.is_absolute() or ".." in folder.parts:
        raise ValueError(f"the folder must be a relative path inside the repo, got {text!r}")
    return ref, folder.as_posix()


def resolve_model_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the model snapshot it names.
    The same ``hf://`` syntax as :func:`resolve_data_path`, with an optional
    folder after the revision for a repo that holds several models
    (:func:`split_model_path`); only that folder is downloaded. The caller picks
    the repo type, since the path alone does not say which it names."""
    if not is_hub_path(path):
        return Path(path)
    ref, folder = split_model_path(path)
    if folder is None:
        return _download_snapshot(ref, "model")
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        ref.repo_id, repo_type="model", revision=ref.revision, allow_patterns=[f"{folder}/*"]
    )
    log.info("Resolved %s to %s/%s", ref, snapshot, folder)
    return Path(snapshot) / folder


def pin_data_path(path: str | Path) -> str:
    """``path`` pinned to an immutable revision: an ``hf://`` reference is
    resolved and returned as ``hf://<repo>@<commit>[/<folder>]`` (unchanged when
    the commit cannot be read from the snapshot); a local path is returned as is."""
    text = str(path)
    if not is_hub_path(text):
        return text
    ref = HubRef.parse(text)
    commit = _snapshot_commit(resolve_data_path(text), ref.folder)
    return str(HubRef(ref.repo_id, commit, ref.folder)) if commit else text


def _snapshot_commit(resolved: Path, folder: str | None = None) -> str | None:
    """The commit a resolved Hub snapshot holds: the cache lays snapshots out
    as ``snapshots/<commit>``, so the directory's own name is the revision.
    ``resolved`` is that directory, or ``folder`` inside it."""
    if folder:
        depth = len(PurePosixPath(folder).parts)
        if tuple(resolved.parts[-depth:]) != PurePosixPath(folder).parts:
            return None
        resolved = resolved.parents[depth - 1]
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
        if ref.folder:
            provenance["folder"] = ref.folder
        if ref.revision:
            provenance["revision"] = ref.revision
        if resolved is not None:
            commit = _snapshot_commit(Path(resolved), ref.folder)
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


def _check_repo_name(name: str, what: str) -> None:
    """A name the Hub accepts for a repo (what its client's own validator
    enforces): identifier characters, not starting or ending with ``.`` or
    ``-``, no ``..`` or ``--``, at most 96 characters."""
    if (
        not 1 <= len(name) <= 96
        or re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None
        or name[0] in ".-"
        or name[-1] in ".-"
        or ".." in name
        or "--" in name
        or name.endswith(".git")
    ):
        raise ValueError(f"{what} must be a Hub repo name (letters, digits, . _ -), got {name!r}")


def _check_name(name: str) -> None:
    """A collection name is one path segment and a Hub repo name: it names
    ``dest/<name>`` and the repo ``<org>/<name>``, so it stays
    within the repo-name charset — no separators, whitespace or Markdown
    punctuation can be in it."""
    _check_repo_name(name, "the collection name")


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


def verify_checksums(root: Path, *, local_collections: bool = False) -> list[str]:
    """Problems with the collection under ``root`` against its ``checksums.sha256``:
    an empty list, missing, altered or unlisted files, as messages. Empty means every
    listed file matches and nothing else is there. The dataset card, the fetch record
    and hidden entries (cache directories) are not listed and not errors.
    ``local_collections`` (checking a copy in use, never a download) also leaves out a
    directory holding its own ``manifest.json`` and nothing listed: a collection written
    beside the fetched ones, such as a rendered camera view."""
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
    # with local_collections, a collection written locally beside the listed files (a
    # rendered camera view, with its own manifest.json and nothing listed inside) is its
    # own, not this one's; a download is always checked whole
    local = {
        m.parent.relative_to(root)
        for m in root.rglob("manifest.json")
        if local_collections
        and m.parent != root
        and not any(rel.startswith(f"{m.parent.relative_to(root).as_posix()}/") for rel in entries)
    }
    for p in sorted(root.rglob("*")):
        rel_path = p.relative_to(root)
        if any(rel_path == d or d in rel_path.parents for d in local):
            continue
        if p.is_symlink() and p.is_dir():  # a door out of the collection no list covers
            problems.append(f"symlinked directory: {rel_path.as_posix()}")
            continue
        hidden = any(part.startswith(".") for part in rel_path.parts)
        skip = hidden or rel_path in (Path(CHECKSUMS), Path(CARD), Path(FETCH_RECORD))
        if p.is_file() and not skip and rel_path.as_posix() not in entries:
            problems.append(f"unlisted: {rel_path.as_posix()}")
    return problems


# -- fetch and publish -------------------------------------------------------------

ORG = "jepa-agent"


def repo_id(name: str, org: str = ORG) -> str:
    return f"{org}/{name}"


def commit_of(rid: str, revision: str | None, repo_type: str = "dataset") -> str:
    """The commit the revision names, as the Hub says. Raises when the Hub
    cannot be asked — offline, no access, a revision the repo does not have —
    so a caller that needs the commit can refuse."""
    from huggingface_hub import HfApi

    api = HfApi()
    if repo_type == "dataset":
        info: Any = api.dataset_info(rid, revision=revision)
    else:
        info = api.model_info(rid, revision=revision)
    return str(info.sha)


def lfs_sha256(rid: str, revision: str | None, filename: str) -> str:
    """The sha256 the Hub records for ``filename`` in the model repo ``rid``
    at ``revision``: the digest of its LFS object, read from the repo's file
    metadata, with nothing downloaded. Raises when the Hub cannot be asked,
    when this user cannot download from the repo (e.g. a gated repo whose
    terms were not accepted), when the repo holds no ``filename``, or when that
    file is not LFS-tracked (a file outside LFS has no digest to name)."""
    from huggingface_hub import HfApi

    api = HfApi()
    # a gated repo shows its metadata to anyone, so the digest alone does not
    # prove the tasks will be able to download the weights
    api.auth_check(rid, repo_type="model")
    info: Any = api.model_info(rid, revision=revision, files_metadata=True)
    for sibling in info.siblings or []:
        if sibling.rfilename == filename:
            if sibling.lfs is None:
                raise ValueError(
                    f"{filename} in {rid}@{revision} is not LFS-tracked, "
                    "so the Hub records no sha256 for it"
                )
            return str(sibling.lfs.sha256).lower()
    raise ValueError(f"{rid}@{revision} holds no {filename}")


def _carry_over(old: Path, new: Path) -> tuple[list[str], list[str]]:
    """Move what was added locally to the copy at ``old`` into the fetched copy at
    ``new``: every file or directory the old copy's checksums do not list (a rendered
    camera view, a frame or feature cache). A local directory the new copy also has is
    merged into it entry by entry. Returns the moved paths, and the local ones the new
    copy has no room for (it holds a file at that path, or at a directory on the way),
    which stay in ``old``. The downloader's own files (``.gitattributes``, ``.cache``) are
    the old download's, not local. Without a checksum list that names files (a copy
    fetched unverified, or made by hand) local files cannot be told from the old
    revision's, which is a ``ValueError``."""
    tracked = set(read_checksums(old)) if (old / CHECKSUMS).is_file() else None
    if not tracked:
        raise ValueError(f"no {CHECKSUMS} that lists its files")
    covered = {
        Path(rel).parents[i].as_posix() for rel in tracked for i in range(len(Path(rel).parts) - 1)
    }
    moved: list[str] = []
    stranded: list[str] = []

    def walk(rel: Path) -> None:
        for entry in sorted((old / rel).iterdir()):
            path = rel / entry.name
            key = path.as_posix()
            listed_file = key in tracked and not (entry.is_dir() and not entry.is_symlink())
            if key in (CHECKSUMS, CARD, FETCH_RECORD, *_DOWNLOAD_FILES) or listed_file:
                continue  # the old revision's file (a directory there now is local)
            target = new / path
            free = not target.exists() and not target.is_symlink()
            merge_into = target.is_dir() and not target.is_symlink()
            if entry.is_dir() and not entry.is_symlink() and (key in covered or merge_into):
                if merge_into or free:
                    walk(path)  # holds tracked files, or the new copy has it: go inside
                else:
                    stranded.append(key)  # the new copy holds a file where it was
            elif free and all(
                not (new / up).exists() or (new / up).is_dir() for up in path.parents
            ):
                target.parent.mkdir(parents=True, exist_ok=True)
                entry.rename(target)
                moved.append(key)
            elif not (entry.is_dir() and key in covered):
                stranded.append(key)

    walk(Path())
    return moved, stranded


def _fetched_commit(root: Path) -> str | None:
    """The commit the fetch record of the copy at ``root`` names, if it has one."""
    try:
        commit = json.loads((root / FETCH_RECORD).read_text()).get("commit")
    except (OSError, ValueError, AttributeError):
        return None
    return commit if isinstance(commit, str) else None


def _settle_replaced(target: Path) -> None:
    """Finish replacing the copy at ``target``: the old copy, moved to
    ``.<name>.replaced``, hands its local additions to the new one (:func:`_carry_over`)
    and is removed; with no new copy in place (a fetch stopped between the two renames)
    it is put back. An old copy whose local files cannot be told apart, or cannot all
    move, stays aside whole in ``.<name>.local-*``. Safe to repeat, so a fetch stopped
    anywhere loses no local file."""
    replaced = target.with_name(f".{target.name}.replaced")
    if not replaced.exists():
        return
    if not target.exists():
        replaced.rename(target)
        return
    try:
        kept, stranded = _carry_over(replaced, target)
    except ValueError as err:  # no usable checksum list: local files cannot be told apart
        kept, stranded = [], [f"all of it ({err})"]
    if kept:
        log.info("Kept %d local additions to %s: %s", len(kept), target, ", ".join(kept))
        if _fetched_commit(replaced) is None or _fetched_commit(replaced) != _fetched_commit(
            target
        ):
            log.warning(
                "They were made from the previous revision of %s; render a view again "
                "if the new revision changed its source frames",
                target,
            )
    if stranded:  # never deleted: the old copy stays aside, holding them
        aside = target.with_name(f".{target.name}.local-{time.time_ns()}")
        replaced.rename(aside)
        log.warning(
            "The new %s has no room for %d local files (%s); they stay in %s",
            target,
            len(stranded),
            ", ".join(stranded),
            aside,
        )
        return
    shutil.rmtree(replaced)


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
    collection, and files the new revision dropped do not linger. What was added
    to the old copy locally (rendered views, caches: anything its checksums do not
    list) moves into the new one (:func:`_carry_over`); an old copy with no checksum
    list to tell them by stays aside whole. The
    revision's commit is recorded in ``.jepa-agent-fetch.json``. A destination that is
    a symbolic link or not a directory is refused, and a second fetch of the same
    collection waits for the first."""
    _check_name(name)
    dest = Path(dest)
    target = dest / name
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"{target} is a symbolic link or not a directory; fetch replaces a folder")
    dest.mkdir(parents=True, exist_ok=True)
    lock = lock_beside(target, wait=True)  # two fetches share the staging names
    try:
        return _fetch_locked(name, dest, revision, repo, require_checksums)
    finally:
        os.close(lock)


def lock_beside(out: Path, *, wait: bool = False, shared: bool = False) -> int:
    """An exclusive lock on ``.<name>.lock`` beside ``out``, for whatever writes ``out``:
    the descriptor to close when done (the file stays, hidden). ``flock`` conflicts
    between two opens even in one process, and the system releases it when the process
    ends, even when killed, so a preempted writer never blocks a rerun. The file is
    created group-writable under the umask, so anyone who may write ``out`` may lock it.
    A lock held elsewhere is refused, or with ``wait`` waited for.

    With ``shared``, the lock of whatever needs ``out`` to stay as it is while it works (a
    cache build inside it): any number hold it together, and it conflicts only with a
    writer's exclusive one."""
    flags = os.O_CREAT | (os.O_RDONLY if shared else os.O_RDWR)
    fd = os.open(out.with_name(f".{out.name}.lock"), flags, 0o666)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:  # held: not an unsupported filesystem or another error
        os.close(fd)
        raise FileExistsError(f"another writer of {out} is running") from None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _fetch_locked(
    name: str, dest: Path, revision: str | None, repo: str | None, require_checksums: bool
) -> Path:
    from huggingface_hub import snapshot_download

    target = dest / name
    stage = dest / f".{name}.partial"
    rid = repo or repo_id(name)
    if stage.exists():
        shutil.rmtree(stage)
    _settle_replaced(target)  # an earlier fetch stopped mid-replacement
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
    if target.exists():
        target.rename(target.with_name(f".{name}.replaced"))
    stage.rename(target)
    _settle_replaced(target)  # local additions move over only once the new copy is in place
    log.info("Fetched %s to %s (commit %s)", rid, target, record["commit"])
    return target


# License ids the Hub recognizes in a card's front matter (a subset of its list);
# "other" is the Hub's own id for a license described in the card text.
LICENSES = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc0-1.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc-by-nc-4.0",
        "cc-by-nc-sa-4.0",
        "cc-by-nd-4.0",
        "cc-by-nc-nd-4.0",
        "gpl-3.0",
        "lgpl-3.0",
        "agpl-3.0",
        "mpl-2.0",
        "openrail",
        "openrail++",
        "other",
    }
)


def _check_license(license_id: str) -> None:
    """The license goes into the card's YAML front matter verbatim, so it must be one
    of the Hub's license ids (``mit``, ``cc-by-4.0``, ``apache-2.0``, ...)."""
    if license_id not in LICENSES:
        raise ValueError(
            f"license must be one of the Hub's license ids ({', '.join(sorted(LICENSES))}), "
            f"got {license_id!r}"
        )


def dataset_card(name: str, license_id: str, rid: str, manifest: dict | None) -> str:
    """The card the Hub shows: front matter it indexes, then what a reader needs."""
    _check_license(license_id)
    front = f"---\nlicense: {license_id}\ntags:\n- jepa-agent\npretty_name: {name}\n---\n"
    repo_url = "https://github.com/jepa-agent/jepa-agent"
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


# -- exported models ----------------------------------------------------------------


def _export_problems(export_dir: Path, *, require_digests: bool = True) -> list[str]:
    """Problems with an export directory against its own ``config.json``: an
    empty list means both files are there and every sha256 ``config.json``
    records matches its file. What this checks is what :func:`push_model`
    uploads and :func:`fetch_model` verifies. ``require_digests`` is the
    reader's choice: push and fetch handle only exports that record the map,
    while a local directory from before the map existed still loads — a map
    that is there is always checked."""
    root = Path(export_dir)
    missing = [name for name in (WEIGHTS_FILE, CONFIG_FILE) if not (root / name).is_file()]
    if missing:
        return [f"missing: {name}" for name in missing]
    try:
        config = json.loads((root / CONFIG_FILE).read_text())
    except (OSError, ValueError) as err:
        return [f"unreadable {CONFIG_FILE}: {err}"]
    if not isinstance(config, dict):
        return [f"{CONFIG_FILE} is not a JSON object"]
    digests = config.get("sha256")
    if digests is None and not require_digests:
        return []  # an export from before the map existed
    if not isinstance(digests, dict) or WEIGHTS_FILE not in digests:
        return [f"{CONFIG_FILE} records no sha256 for {WEIGHTS_FILE}"]
    problems = []
    for rel, digest in sorted(digests.items()):
        try:  # the map names files inside the export, like a checksum list
            _check_rel(rel)
        except ValueError:
            problems.append(f"invalid path in the sha256 map: {rel!r}")
            continue
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(path) != digest:
            problems.append(f"altered: {rel}")
    return problems


def verify_model_export(export_dir: Path, what: str, *, require_digests: bool = True) -> None:
    """Refuse an export directory whose files do not match the sha256 its own
    ``config.json`` records. One check, shared by every reader of an export —
    fetch after download, load before building the model — so a repo whose
    ``model.safetensors`` was replaced without its config (a Hub UI upload)
    fails to load, not only to fetch."""
    problems = _export_problems(export_dir, require_digests=require_digests)
    if problems:
        raise RuntimeError(f"{what} failed verification:\n  " + "\n  ".join(problems))


def _model_ref(name_or_ref: str) -> tuple[str, str | None]:
    """(repo id, revision) from a bare ``<name>[@<revision>]`` or a full
    ``hf://`` model path."""
    text = str(name_or_ref)
    if is_hub_path(text):
        ref = HubRef.parse(text)
        return ref.repo_id, ref.revision
    name, at, revision = text.partition("@")
    _check_name(name)
    if at and not revision:
        raise ValueError(f"empty revision in {text!r}")
    return repo_id(name), revision or None


def _class_name(target: str) -> str:
    return target.rsplit(".", 1)[-1]


def _encoder_nodes(encoder: Any) -> Iterator[dict]:
    """The encoder config and every encoder config nested under it, outermost
    first: a ``ConcatEncoder``'s parts (one shared ``encoder`` or ``encoders``
    keyed by part), a ``GridPool``'s ``encoder``."""
    if not isinstance(encoder, dict):
        return
    yield encoder
    parts = encoder.get("encoders")
    if isinstance(parts, dict):
        for part in parts.values():
            yield from _encoder_nodes(part)
    yield from _encoder_nodes(encoder.get("encoder"))


def _is_dino(model_cfg: dict) -> bool:
    """The model config names a DINOv2 encoder — the plain or the projected
    one, at the top or nested under a ``ConcatEncoder`` or ``GridPool`` — so
    the weights derive from DINOv2."""
    return any(
        _class_name(str(node.get("_target_", ""))).endswith("DinoV2Encoder")
        for node in _encoder_nodes(model_cfg.get("encoder"))
    )


def _encoder_line(model_cfg: dict) -> str:
    """What the model config says the encoder is: the encoder class, with the
    classes nested under it (a ``ConcatEncoder``'s or ``GridPool``'s encoder),
    the projector class and the backbone ``name`` when the config records
    them."""
    encoder = model_cfg.get("encoder") or {}
    if not isinstance(encoder, dict) or not encoder.get("_target_"):
        return ""
    names: list[str] = []
    for node in _encoder_nodes(encoder):
        if node.get("_target_"):
            names.append(_class_name(str(node["_target_"])))
        projector = node.get("projector")
        if isinstance(projector, dict) and projector.get("_target_"):
            names.append(_class_name(str(projector["_target_"])))
        if node.get("name"):
            names.append(str(node["name"]))
    names = list(dict.fromkeys(names))  # a shared encoder is named once
    head, *rest = names
    return f"`{head}`" + (f" (`{'`, `'.join(rest)}`)" if rest else "")


#: the one metric namespace bench records (``jepa_agent.bench`` keeps every
#: other log key out of a table): ``final_eval/<name>``, the name one word of
#: identifier characters — a name that is anything else is not a metric name
_METRIC = re.compile(r"final_eval/[A-Za-z0-9_]+")


def _results_table(results: dict) -> str:
    """A markdown table from a ``ja bench table --format json`` output: one
    row per metric, mean ± sample SD over the seeds that recorded. Metric
    names and cell numbers are validated, and each name is quoted as inline
    code, so a table cannot inject into the card."""
    metrics = results.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("the results table records no metrics")
    lines = ["| metric | mean ± sample SD |", "| --- | --- |"]
    for metric, entry in metrics.items():
        if not isinstance(metric, str) or _METRIC.fullmatch(metric) is None:
            raise ValueError(
                f"the metric name {metric!r} in the results table is not final_eval/<name>"
            )
        if not isinstance(entry, dict) or "mean" not in entry:
            raise ValueError(f"the results entry for {metric!r} is not a bench table metric")
        mean = entry["mean"]
        if mean is None:  # a metric no run recorded: the empty cell, as bench renders it
            cell = "—"
        elif isinstance(mean, int | float) and not isinstance(mean, bool):
            cell = f"{mean:.3f}"
            if (sd := entry.get("sd")) is not None:
                if not isinstance(sd, int | float) or isinstance(sd, bool):
                    raise ValueError(f"the results SD for {metric!r} is not a number")
                cell += f" ± {sd:.3f}"
            if (n := entry.get("n")) is not None:
                if not isinstance(n, int) or isinstance(n, bool):
                    raise ValueError(f"the results n for {metric!r} is not an integer")
                cell += f" (n={n})"
        else:
            raise ValueError(f"the results mean for {metric!r} is not a number")
        lines.append(f"| `{metric}` | {cell} |")
    return "\n".join(lines)


#: what a published value may be built of. A token is one word of identifier
#: characters — no whitespace, no slash, no punctuation Markdown gives
#: meaning to
_TOKEN = r"[A-Za-z0-9_.-]+"


def _check_token(value: Any, what: str) -> None:
    """A published value that can carry neither a local path nor Markdown
    structure: one word of identifier characters, and not ``.`` or ``..``.
    Everything the card and the published ``config.json`` quote is a token,
    which is what keeps local paths and card-content injection out of what
    is uploaded."""
    if (
        not isinstance(value, str)
        or re.fullmatch(_TOKEN, value) is None
        or value in ("", ".", "..")
    ):
        raise ValueError(f"{what} must be one word of letters, digits, . _ -, got {value!r}")


#: a version, as PEP 440's canonical form writes it — the shape
#: ``packaging.version.Version`` round-trips, and ``jepa_agent.__version__``
#: is
_VERSION = re.compile(
    r"([0-9]+!)?"  # the epoch
    r"[0-9]+(\.[0-9]+)*"  # the release: N(.N)*
    r"(([ab]|rc)[0-9]+)?"  # a pre-release: a1, b2, rc3
    r"(\.post[0-9]+)?"  # a post-release
    r"(\.dev[0-9]+)?"  # a dev release
    r"(\+[a-z0-9]+(\.[a-z0-9]+)*)?"  # a local version: +g4c7fd77
)


def _check_version(value: Any, what: str) -> None:
    """A version string that is a version: a strict PEP 440 parse accepts it
    (``0.1.0``, ``0.1.0.dev1+g4c7fd77``), and a token that is not one —
    ``0.1.0 (scratch)``, a key — refuses the push."""
    if not isinstance(value, str) or _VERSION.fullmatch(value) is None:
        raise ValueError(f"{what} must be a PEP 440 version, got {value!r}")


#: the one package a hydra target may name a class from: the config is what the
#: loader instantiates, so this is the whole of what it can build
_PACKAGE = "jepa_agent."


def _check_class_path(target: Any, what: str) -> None:
    """A hydra ``_target_``: a dotted path of Python identifiers inside the
    ``jepa_agent.`` package — the class name the card quotes from it names a
    class, and the only code a loaded config can build is the package's own,
    never ``os.system`` or anything else importable."""
    if (
        not isinstance(target, str)
        or not target.startswith(_PACKAGE)
        or not all(part.isidentifier() for part in target.split("."))
    ):
        raise ValueError(
            f"{what} must be a dotted Python class path inside the jepa_agent "
            f"package, got {target!r}"
        )


def _check_identifier(value: Any, what: str) -> None:
    """A name that names one Python thing — a class, a mode, a backbone id
    like ``dinov2_vits14``: one identifier."""
    if not isinstance(value, str) or not value.isidentifier():
        raise ValueError(f"{what} must be a Python identifier, got {value!r}")


def _check_hex(value: Any, what: str, length: int) -> None:
    """A hexadecimal digest of one length: a git commit (40) or a sha256 (64)."""
    if not isinstance(value, str) or re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value) is None:
        raise ValueError(f"{what} must be {length} hexadecimal characters, got {value!r}")


def _check_folder(folder: Any, what: str) -> None:
    """A folder inside a repo, as published: tokens joined by ``/``, so it can
    carry neither a local path nor Markdown structure."""
    if not isinstance(folder, str):
        raise ValueError(f"{what} must be a string, got {folder!r}")
    for part in folder.split("/"):
        _check_token(part, what)


def _check_repo_id(repo: Any) -> None:
    """``<org>/<name>``, each part a Hub repo name — the shape every repo id
    in published provenance has. Anything deeper is a path, not a repo."""
    if not isinstance(repo, str) or repo.count("/") != 1:
        raise ValueError(f"expected <org>/<name>, got {repo!r}")
    org, _, name = repo.partition("/")
    _check_repo_name(org, "the dataset provenance's repo org")
    _check_repo_name(name, "the dataset provenance's repo name")


def _published_dataset(dataset: Any) -> dict[str, Any] | None:
    """The dataset provenance that may leave the machine it trained on: a
    dataset that came from the Hub (or a fetched collection) keeps the repo
    and commit that name it exactly, and a local one is named by its last path
    component alone. Anything else — a local path under another key, a
    basename with a slash in it — refuses the push; ``None`` when there is no
    dataset provenance to publish."""
    if dataset is None:
        return None
    if not isinstance(dataset, dict):
        raise ValueError(f"the dataset provenance is not a mapping: {dataset!r}")
    if any(dataset.get(key) is not None for key in ("repo", "folder", "revision", "commit")):
        if dataset.get("repo") is None:
            raise ValueError(
                "the dataset provenance names a folder, revision or commit but no repo"
            )
        _check_repo_id(dataset["repo"])
        out = {"repo": dataset["repo"]}
        if dataset.get("folder") is not None:
            _check_folder(dataset["folder"], "the dataset provenance's folder")
            out["folder"] = dataset["folder"]
        if dataset.get("revision") is not None:
            _check_token(dataset["revision"], "the dataset provenance's revision")
            out["revision"] = dataset["revision"]
        if dataset.get("commit") is not None:
            _check_hex(dataset["commit"], "the dataset provenance's commit", 40)
            out["commit"] = dataset["commit"]
        return out
    local = dataset.get("local")
    if local is None and dataset.get("path") is not None:
        local = Path(str(dataset["path"])).name  # a local path never publishes; its basename may
    if local is None:
        return None
    _check_token(local, "the dataset provenance's local name")
    return {"local": local}


def _check_model_node(node: Any, where: str) -> None:
    """The architecture node is published as it stands — ``build_jepa_wm``
    needs its shape — and instantiated as it stands on load, so every key and
    string in it must be a token: a hydra target, a backbone name, a mode. A
    local path or Markdown structure in any of them refuses the push (the
    card quotes the encoder's class and backbone name), a ``_target_`` must
    be a class path inside the package, and no string may carry a hydra
    interpolation or resolver (``${...}``), which a loaded config would
    resolve against the loader's own environment."""
    if isinstance(node, dict):
        for key, value in node.items():
            _check_token(key, f"the key {key!r} of {where}")
            if key == "_target_":
                _check_class_path(value, f"the hydra target of {where}")
            _check_model_node(value, f"{where}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _check_model_node(value, f"{where}[{i}]")
    elif isinstance(node, str):
        if "${" in node:  # an interpolation would resolve on read, not on write
            raise ValueError(f"{where} carries a hydra interpolation or resolver: {node!r}")
        _check_token(node, f"the value of {where}")
    elif node is not None and not isinstance(node, int | float | bool):
        raise ValueError(f"{where} in the model config is not config data: {node!r}")


def check_model_config(model: Any) -> None:
    """The ``model`` node of an export's ``config.json``, validated before
    anything is built from it. One check for both sides of the Hub: the node
    is what ``build_jepa_wm`` instantiates on load and what
    :func:`_published_config` publishes on push, so what is published is what
    loads. Every ``_target_`` must name a class inside the ``jepa_agent.``
    package — never ``os.system``, ``builtins.eval``, ``subprocess.run`` or
    any other importable callable — and no string may carry a hydra
    interpolation or resolver, so a config changed after its weights were
    recorded cannot name code to run or read the loader's environment."""
    if not isinstance(model, dict):
        raise ValueError(f"the model config is not a mapping: {model!r}")
    _check_model_node(model, "model")


def _published_config(config: Any) -> dict[str, Any]:
    """The ``config.json`` that may leave the machine, rebuilt from an
    allowlist: the fields a published model needs, each validated — by type,
    and by what the field holds (a version that is a version, a name that
    names a class or a backbone) — and nothing else, so no field the export
    recorded (or an editor added) can carry a local path or anything
    unexamined. Refuses the push when a listed field fails its check."""
    if not isinstance(config, dict):
        raise ValueError(f"{CONFIG_FILE} is not a JSON object")
    version = config.get("format_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != EXPORT_FORMAT_VERSION
    ):
        raise ValueError(
            f"unsupported export format_version={version!r} (expected {EXPORT_FORMAT_VERSION})"
        )
    model = config.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{CONFIG_FILE} records no model config")
    for node in _encoder_nodes(model.get("encoder")):
        if node.get("name") is not None:
            # the backbone ids the card quotes beside the encoder classes, checked
            # before the walk so the refusal names the field, not just the value
            _check_identifier(node["name"], "the encoder's backbone name")
    check_model_config(model)
    dims: dict[str, int] = {}
    for key in ("action_dim", "proprio_dim"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{CONFIG_FILE}'s {key} is not an integer: {value!r}")
        dims[key] = value
    digests = config.get("sha256")
    if not isinstance(digests, dict) or WEIGHTS_FILE not in digests:
        raise ValueError(f"{CONFIG_FILE} records no sha256 for {WEIGHTS_FILE}")
    for rel, digest in digests.items():
        _check_rel(rel)  # the map names files inside the export, like a checksum list
        _check_hex(digest, f"the sha256 recorded for {rel}", 64)
    prov_in = config.get("checkpoint")
    if not isinstance(prov_in, dict):
        raise ValueError(f"{CONFIG_FILE} records no checkpoint provenance")
    prov: dict[str, Any] = {}
    if prov_in.get("sha256") is not None:
        _check_hex(prov_in["sha256"], "the checkpoint's sha256", 64)
        prov["sha256"] = prov_in["sha256"]
    if prov_in.get("env") is not None:
        _check_token(prov_in["env"], "the env the checkpoint trained on")
        prov["env"] = prov_in["env"]
    for key in ("epoch", "frameskip"):
        value = prov_in.get(key)
        if value is not None:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"the checkpoint's {key} is not an integer: {value!r}")
            prov[key] = value
    if prov_in.get("git_commit") is not None:
        _check_hex(prov_in["git_commit"], "the git commit the checkpoint trained at", 40)
        prov["git_commit"] = prov_in["git_commit"]
    dataset = _published_dataset(prov_in.get("dataset"))
    if dataset is not None:
        prov["dataset"] = dataset
    out: dict[str, Any] = {
        "format_version": version,
        "model": model,
        **dims,
        "sha256": digests,
        "checkpoint": prov,
    }
    if (recorded_version := config.get("jepa_agent_version")) is not None:
        _check_version(recorded_version, "the jepa_agent_version")
        out["jepa_agent_version"] = recorded_version
    if (stats := config.get("norm_stats")) is not None:
        out["norm_stats"] = _published_norm_stats(stats)
    return out


def _published_norm_stats(stats: Any) -> dict[str, list[float]]:
    """The normalization statistics as the six named lists of finite floats
    (:data:`jepa_agent.data.stats.STATS_KEYS`), nothing else."""
    if not isinstance(stats, dict) or set(stats) != set(NORM_STATS_KEYS):
        raise ValueError(f"{CONFIG_FILE}'s norm_stats must hold exactly {list(NORM_STATS_KEYS)}")
    out: dict[str, list[float]] = {}
    for key in NORM_STATS_KEYS:
        values = stats[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{CONFIG_FILE}'s norm_stats[{key!r}] is not a non-empty list")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int | float) or value != value:
                raise ValueError(f"{CONFIG_FILE}'s norm_stats[{key!r}] holds a non-number")
            if value in (float("inf"), float("-inf")):
                raise ValueError(f"{CONFIG_FILE}'s norm_stats[{key!r}] holds an infinity")
        out[key] = [float(v) for v in values]
    return out


# a Windows drive prefix (C:\ or C:/); \b keeps it off "https://" and the
# "key": value pairs of JSON text
_DRIVE = re.compile(r"\b[A-Za-z]:[\\/]")


def _names_a_path(word: str) -> bool:
    """A word that looks like a filesystem path: absolute, deeper than the
    ``org/name`` shape published values have, home-relative, or on a drive
    letter. A URL or an ``hf://`` reference is not one."""
    if "~" in word or _DRIVE.search(word):
        return True
    return "://" not in word and (word.startswith(("/", "\\")) or len(word.split("/")) > 2)


def _refuse_local_paths(files: dict[str, str]) -> None:
    """Nothing uploaded may name a local filesystem path. Every published
    field is a validated token before this runs, so this is the backstop
    over the bytes about to leave the machine: a word that looks like a path,
    wherever it lives, still refuses the push."""
    for name, text in files.items():
        for word in text.split():
            if _names_a_path(word):
                raise ValueError(f"the {name} to upload names a local filesystem path: {word!r}")


#: credential shapes, wherever in the bytes they sit: the token prefixes
#: real services use, and a PEM key block header
_SECRET_SHAPES = (
    (re.compile(r"hf_[A-Za-z0-9]{30,}"), "a Hugging Face token"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "an API key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "a GitHub token"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "an AWS access key id"),
    (re.compile(r"-----BEGIN"), "a key block"),
)
#: 40 or more characters of the base64/hex alphabet in one run: the shape
#: of a random secret. No published value is shaped like that except the
#: digests and commits ``config.json`` records, which the scan knows
_HIGH_ENTROPY = re.compile(r"[A-Za-z0-9+/=]{40,}")


def _refuse_secrets(files: dict[str, str], config: dict, data_commit: str | None = None) -> None:
    """Nothing uploaded may carry a credential. Every published field is
    validated before this runs, so this is the backstop over the bytes about
    to leave the machine: a credential shape — a token prefix, a PEM header,
    or a high-entropy string that is not one of the digests and commits the
    config itself records — refuses the push, wherever in the bytes it sits
    (the model node is published as it stands, so a token planted in any of
    its fields survives field validation; this is what catches it)."""
    prov = config.get("checkpoint") or {}
    dataset = prov.get("dataset") or {}
    known = {str(value) for value in (config.get("sha256") or {}).values()}
    known |= {
        str(value)
        for value in (
            prov.get("sha256"),
            prov.get("git_commit"),
            dataset.get("commit"),
            data_commit,
        )
        if value is not None
    }
    for name, text in files.items():
        for pattern, what in _SECRET_SHAPES:
            if pattern.search(text):
                raise ValueError(f"the {name} to upload looks like {what}")
        for blob in _HIGH_ENTROPY.findall(text):
            if blob not in known:
                raise ValueError(
                    f"the {name} to upload carries a high-entropy string that is not one "
                    f"of its recorded digests: {blob[:16]}..."
                )


def _check_results_identity(results: dict, config: dict) -> None:
    """A results table is quoted in the card as this model's numbers, so the
    checkpoint identity it records — what ``ja bench table --format json``
    echoes from the records it aggregated — must name these weights: the
    export's own ``model.safetensors``, or the training checkpoint it came
    from."""
    checkpoint = results.get("checkpoint") if isinstance(results, dict) else None
    sha256 = checkpoint.get("sha256") if isinstance(checkpoint, dict) else None
    if not isinstance(sha256, str):
        raise ValueError("the results table records no checkpoint identity")
    digests = config.get("sha256")
    weights = digests.get(WEIGHTS_FILE) if isinstance(digests, dict) else None
    provenance = config.get("checkpoint") or {}
    if sha256 not in (weights, provenance.get("sha256")):
        raise ValueError(f"the results table is for checkpoint sha256 {sha256}, not this export")


def _training_data_ref(ref: str) -> HubRef:
    """The ``hf://<org>/<name>@<commit>[/<folder>]`` dataset a card names as the training
    data, pinned to a 40-hex commit: the card quotes it, so it is validated
    like the provenance it stands in for."""
    parsed = HubRef.parse(ref)
    _check_repo_id(parsed.repo_id)
    _check_hex(parsed.revision, "the training data's commit", 40)
    if parsed.folder is not None:
        _check_folder(parsed.folder, "the training data's folder")
    return parsed


def _data_name(repo: str, folder: str | None) -> str:
    """How a card names a dataset: the repo, or the folder inside it."""
    return f"`{folder}/` in `{repo}`" if folder else f"`{repo}`"


def model_card(
    name: str,
    license_id: str,
    rid: str,
    config: dict,
    results: dict | None = None,
    training_data: str | None = None,
) -> str:
    """The card the Hub shows for an exported model: front matter it indexes,
    then what a reader needs. ``config`` is the published one — the allowlist
    :func:`_published_config` validated — so every value the card states is a
    token that cannot carry a path or Markdown structure; a field the config
    does not record is omitted, a results table appears only when one is
    given, never invented. ``training_data``, an ``hf://`` dataset pinned to
    its commit, names the Hub dataset the weights trained on when the
    provenance records only a local copy; that dataset's card carries the
    data's license and credit. Provenance that already names a Hub dataset
    refuses it, so the card cannot contradict ``config.json``."""
    _check_license(license_id)
    front = f"---\nlicense: {license_id}\ntags:\n- jepa-agent\npretty_name: {name}\n---\n"
    repo_url = "https://github.com/jepa-agent/jepa-agent"
    model_cfg = config.get("model") or {}
    prov = config.get("checkpoint") or {}
    dataset = prov.get("dataset") or {}
    data_ref = None if training_data is None else _training_data_ref(training_data)
    if data_ref is not None and dataset.get("repo"):
        raise ValueError(
            f"the provenance already names the training data ({dataset['repo']}); "
            "--training-data is for a run on a local copy"
        )
    body = [f"# {name}", "", f"A [jepa-agent]({repo_url}) JEPA world model."]
    if prov.get("env"):
        body.append(f"- Environment: `{prov['env']}`.")
    if encoder := _encoder_line(model_cfg):
        body.append(f"- Encoder: {encoder}.")
    if data_ref is not None:
        body.append(
            f"- Training data: {_data_name(data_ref.repo_id, data_ref.folder)} "
            f"at commit `{data_ref.revision}` "
            "(its card gives the data's license and credit)."
        )
    elif dataset.get("repo"):
        data = _data_name(dataset["repo"], dataset.get("folder"))
        if dataset.get("commit"):
            data += f" at commit `{dataset['commit']}`"
        body.append(f"- Training data: {data}.")
    elif dataset.get("local"):
        body.append(f"- Training data: local dataset `{dataset['local']}`.")
    if prov.get("epoch") is not None:
        body.append(f"- Checkpoint epoch: {prov['epoch']}.")
    if prov.get("frameskip") is not None:
        body.append(f"- Frameskip: {prov['frameskip']}.")
    if prov.get("git_commit"):
        body.append(f"- Trained at jepa-agent commit `{prov['git_commit']}`.")
    if _is_dino(model_cfg):
        body += ["", "The visual encoder derives from DINOv2 (Apache-2.0, Meta)."]
    body += [
        "",
        f'Load it with `load_jepa_wm("hf://{rid}@<revision>")` '
        "(`jepa_agent.models.checkpoint`): "
        f"`{WEIGHTS_FILE}` holds the state dict, `{CONFIG_FILE}` the config that "
        "rebuilds it.",
    ]
    if results is not None:
        body += ["", "## Results", "", _results_table(results)]
    return front + "\n".join(body) + "\n"


def push_model(
    export_dir: Path,
    name: str,
    license_id: str,
    private: bool = True,
    message: str | None = None,
    results: dict | None = None,
    training_data: str | None = None,
    repo: str | None = None,
) -> str:
    """Card and upload the export directory ``export_dir`` as the model
    ``name``; returns the commit. ``repo`` names the model repo when it is not
    ``<org>/<name>``.

    The export is copied into a staging directory only this push owns — in
    the default temp location, which the push can always write even when the
    export sits under a read-only folder — and that copy is what is verified,
    carded and uploaded, so a re-export running while the push runs cannot
    put files from two exports in one repo, and neither can another push of
    the same export. Exactly three files are uploaded: ``model.safetensors``,
    the ``config.json`` rebuilt from the allowlist of validated fields
    (:func:`_published_config`) and a card generated from that — regenerated
    on every push so it cannot drift. Nothing uploaded names a local
    filesystem path or carries a credential: every published field is
    validated, and the card and config are scanned for path-looking words
    and secret-shaped strings as a backstop before anything is sent.
    ``results`` — a ``ja bench table --format json``
    output — is quoted in the card only after its checkpoint identity names
    these weights. A repo that already exists keeps its visibility, so a
    public one is refused unless ``private=False`` says that is intended.
    ``training_data``, an ``hf://`` dataset pinned to its commit, is named in
    the card as the training data."""
    _check_name(name)  # what fetch will accept later
    _check_license(license_id)  # before any upload, card or not
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    src = Path(export_dir)
    if not src.is_dir():
        raise FileNotFoundError(src)
    # the staging copy: what is verified, carded and uploaded is one snapshot
    # of the export, not the live directory a re-export may be replacing — in
    # a directory only this push owns, in the default temp location so a
    # read-only export folder is no obstacle
    stage = Path(tempfile.mkdtemp(prefix=f".{src.name}."))
    try:
        for file_name in (WEIGHTS_FILE, CONFIG_FILE):
            source = src / file_name
            if not source.is_file():
                raise ValueError(f"{src} is not a complete export:\n  missing: {file_name}")
            shutil.copy2(source, stage / file_name)
        problems = _export_problems(stage)
        if problems:
            raise ValueError(f"{src} is not a complete export:\n  " + "\n  ".join(problems))
        # the uploaded config carries only the allowlisted fields, validated;
        # the sha256 map it records covers model.safetensors, which the
        # rebuild copies unchanged
        config = _published_config(json.loads((stage / CONFIG_FILE).read_text()))
        # unsorted, as export_weights writes it: the order of a ConcatEncoder's parts
        # is the order of its views on the channel axis
        (stage / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n")
        if results is not None:
            _check_results_identity(results, config)
        if repo is not None:
            if repo.count("/") != 1:
                raise ValueError(f"expected --repo <org>/<name>, got {repo!r}")
            for part, what in zip(repo.split("/"), ("repo org", "repo name"), strict=True):
                _check_repo_name(part, f"the model {what}")
        rid = repo or repo_id(name)
        (stage / CARD).write_text(model_card(name, license_id, rid, config, results, training_data))
        # the backstop over the exact bytes about to leave: every published
        # field is validated before this, so what is left to catch is a word
        # that names a path or a credential shape the fields missed
        files = {
            CARD: (stage / CARD).read_text(),
            CONFIG_FILE: (stage / CONFIG_FILE).read_text(),
        }
        _refuse_local_paths(files)
        data_commit = None if training_data is None else HubRef.parse(training_data).revision
        _refuse_secrets(files, config, data_commit)
        api = HfApi()
        try:
            existing = api.model_info(rid)
        except RepositoryNotFoundError:
            existing = None
        if existing is not None and private and getattr(existing, "private", None) is False:
            raise RuntimeError(f"{rid} exists and is public; pass --public to upload to it")
        if existing is None:
            api.create_repo(rid, repo_type="model", private=private)
        remote = set() if existing is None else set(api.list_repo_files(rid, repo_type="model"))
        keep = {WEIGHTS_FILE, CONFIG_FILE, CARD}
        stale = sorted(f for f in remote if f not in keep and not f.startswith("."))
        info = api.upload_folder(
            folder_path=str(stage),
            repo_id=rid,
            repo_type="model",
            commit_message=message or f"{name}: upload",
            allow_patterns=sorted(keep),
            delete_patterns=stale or None,
        )
        log.info("Pushed %s to %s (%s)", src, rid, info.oid)
        return str(info.oid)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def fetch_model(name_or_ref: str, revision: str | None = None) -> Path:
    """Download the model repo ``name_or_ref`` names into the Hub cache and
    return its snapshot directory: a complete, digest-verified export.

    The reference is a bare ``<name>``, ``<name>@<revision>`` or a full
    ``hf://`` model path; ``revision`` says the one to read when the
    reference pins none."""
    rid, pinned = _model_ref(name_or_ref)
    if revision is not None and pinned is not None and revision != pinned:
        raise ValueError(f"{name_or_ref!r} pins revision {pinned!r}, not {revision!r}")
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(rid, repo_type="model", revision=revision or pinned))
    verify_model_export(local, rid)
    log.info("Fetched %s to %s (commit %s)", rid, local, local.name)
    return local


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa_agent.hub", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download collections into $DATASET_DIR/<name>, verified")
    p.add_argument("names", nargs="+")
    p.add_argument("--dest", type=Path, default=None, help="defaults to $DATASET_DIR, else data/")
    p.add_argument("--revision", default=None, help="tag or commit; default is the latest")
    p.add_argument("--repo", default=None, help="repo id, when it is not <org>/<name>")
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
    p.add_argument(
        "--license", required=True, dest="license_id", help="Hub license id, e.g. cc-by-4.0"
    )
    p.add_argument("--repo", default=None)
    p.add_argument("--public", action="store_true", help="a public repo (default: private)")
    p.add_argument("--message", default=None)

    p = sub.add_parser("model", help="publish and fetch exported models (jepa_agent.models.export)")
    msub = p.add_subparsers(dest="model_command", required=True)
    p = msub.add_parser("push", help="card and upload an export directory as a model repo")
    p.add_argument("dir", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--license", required=True, dest="license_id", help="Hub license id, e.g. mit")
    p.add_argument("--repo", default=None, help="repo id, when it is not <org>/<name>")
    p.add_argument("--public", action="store_true", help="a public repo (default: private)")
    p.add_argument("--message", default=None)
    p.add_argument(
        "--results",
        type=Path,
        default=None,
        help="a bench table --format json output, quoted in the card",
    )
    p.add_argument(
        "--training-data",
        default=None,
        help="hf://<org>/<name>@<commit>: the Hub dataset the card names as the training data",
    )
    p = msub.add_parser("fetch", help="download a model repo into the Hub cache, verified")
    p.add_argument("name", help="<name>[@<revision>] or an hf:// model path")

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
        problems = verify_checksums(args.dir, local_collections=True)  # a copy in use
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
    if args.command == "model":
        if args.model_command == "push":
            results = None if args.results is None else json.loads(args.results.read_text())
            print(
                push_model(
                    args.dir,
                    args.name,
                    args.license_id,
                    not args.public,
                    args.message,
                    results,
                    args.training_data,
                    args.repo,
                )
            )
        else:
            print(fetch_model(args.name))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

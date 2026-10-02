"""Collections and exported models on the Hugging Face Hub.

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

An exported model (``jepa_agent.models.export``: ``model.safetensors`` +
``config.json``) publishes the same way, as the model repo
``agentic-learning-ai-lab/jepa-agent-<name>``: :func:`push_model` copies the
export into a staging directory, verifies that copy, and uploads it with a
card generated from ``config.json`` — three files, none of them naming a
local path; :func:`fetch_model` downloads a snapshot and verifies it, and
``load_jepa_wm`` resolves an ``hf://`` reference through
:func:`resolve_model_path` under the same check. The CLI is
``python -m jepa_agent.hub`` (``scripts/fetch_data.py`` wraps it).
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
from typing import Any

log = logging.getLogger(__name__)

# -- where a collection's files come from ----------------------------------------

HF_PREFIX = "hf://"
CHECKSUMS = "checksums.sha256"
CARD = "README.md"  # the dataset card, edited on the Hub, so never checksummed
FETCH_RECORD = ".jepa-agent-fetch.json"
# the two files of an export directory (jepa_agent.models.export writes them);
# hub.py owns the names so it can validate one without importing torch
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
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


def _download_snapshot(ref: HubRef, repo_type: str) -> Path:
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(ref.repo_id, repo_type=repo_type, revision=ref.revision))
    # the cache lays snapshots out by commit hash, so the directory names the revision
    log.info("Resolved %s to %s (commit %s)", ref, local, local.name)
    return local


def resolve_data_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the dataset snapshot it names.
    Loaders call this once on the root before joining split subdirectories."""
    if not is_hub_path(path):
        return Path(path)
    return _download_snapshot(HubRef.parse(str(path)), "dataset")


def resolve_model_path(path: str | Path) -> Path:
    """A local directory for ``path``: itself, or the model snapshot it names.
    The same ``hf://`` syntax as :func:`resolve_data_path`; the caller picks
    the repo type, since the path alone does not say which it names."""
    if not is_hub_path(path):
        return Path(path)
    return _download_snapshot(HubRef.parse(str(path)), "model")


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


def _is_dino(model_cfg: dict) -> bool:
    """The model config names a DINOv2 encoder — the plain or the projected
    one — so the weights derive from DINOv2."""
    encoder = model_cfg.get("encoder") or {}
    return isinstance(encoder, dict) and _class_name(str(encoder.get("_target_", ""))).endswith(
        "DinoV2Encoder"
    )


def _encoder_line(model_cfg: dict) -> str:
    """What the model config says the encoder is: the encoder class, with the
    projector class and the backbone ``name`` under it when the config
    records them."""
    encoder = model_cfg.get("encoder") or {}
    if not isinstance(encoder, dict) or not encoder.get("_target_"):
        return ""
    names = [_class_name(str(encoder["_target_"]))]
    projector = encoder.get("projector")
    if isinstance(projector, dict) and projector.get("_target_"):
        names.append(_class_name(str(projector["_target_"])))
    if encoder.get("name"):
        names.append(str(encoder["name"]))
    head, *rest = names
    return f"`{head}`" + (f" (`{'`, `'.join(rest)}`)" if rest else "")


def _results_table(results: dict) -> str:
    """A markdown table from a ``ja bench table --format json`` output: one
    row per metric, mean ± sample SD over the seeds that recorded."""
    metrics = results.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("the results table records no metrics")
    lines = ["| metric | mean ± sample SD |", "| --- | --- |"]
    for metric, entry in metrics.items():
        if not isinstance(entry, dict) or "mean" not in entry:
            raise ValueError(f"the results entry for {metric!r} is not a bench table metric")
        mean = entry["mean"]
        if mean is None:  # a metric no run recorded: the empty cell, as bench renders it
            cell = "—"
        elif isinstance(mean, int | float) and not isinstance(mean, bool):
            cell = f"{mean:.3f}"
            if entry.get("sd") is not None:
                cell += f" ± {entry['sd']:.3f}"
            if entry.get("n") is not None:
                cell += f" (n={entry['n']})"
        else:
            raise ValueError(f"the results mean for {metric!r} is not a number")
        lines.append(f"| {metric} | {cell} |")
    return "\n".join(lines)


#: what marks a local filesystem path in published text: a cluster checkout and
#: its data live under /scratch, a laptop under /Users or /home, and ~ names $HOME
_LOCAL_MARKERS = ("/scratch", "/home", "/Users", "~")


def _publishable_dataset(dataset: Any) -> dict[str, Any]:
    """The dataset block that may leave the machine it trained on: a dataset
    that came from the Hub (or a fetched collection) keeps the repo and commit
    that name it exactly, and a local one is named by its last path component
    alone — a local filesystem path is never published. Input that is already
    one of these is returned unchanged."""
    if not isinstance(dataset, dict):
        return {}
    out = {key: dataset[key] for key in ("repo", "revision", "commit") if dataset.get(key)}
    if out:
        return out
    if dataset.get("local"):
        return {"local": str(dataset["local"])}
    if dataset.get("path"):
        return {"local": Path(str(dataset["path"])).name}
    return {}


def _refuse_local_paths(files: dict[str, str]) -> None:
    """Nothing uploaded may name a local filesystem path. The dataset block is
    sanitized before this runs; this is the backstop over the bytes about to
    leave the machine, so a local path that reaches any other field still
    refuses the push."""
    for name, text in files.items():
        markers = [marker for marker in _LOCAL_MARKERS if marker in text]
        if markers:
            raise ValueError(
                f"the {name} to upload names a local filesystem path "
                f"({', '.join(markers)}); nothing under /scratch, $HOME or ~ is publishable"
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


def model_card(
    name: str, license_id: str, rid: str, config: dict, results: dict | None = None
) -> str:
    """The card the Hub shows for an exported model: front matter it indexes,
    then what a reader needs. Every fact comes from the export's
    ``config.json`` or from the push itself — a field the config does not
    record is omitted, a results table appears only when one is given,
    never invented, and a dataset that was local is named by its last path
    component alone, never its path."""
    _check_license(license_id)
    front = f"---\nlicense: {license_id}\ntags:\n- jepa-agent\npretty_name: {name}\n---\n"
    repo_url = "https://github.com/agentic-learning-ai-lab/jepa-agent"
    model_cfg = config.get("model") or {}
    prov = config.get("checkpoint") or {}
    dataset = _publishable_dataset(prov.get("dataset"))
    body = [f"# {name}", "", f"A [jepa-agent]({repo_url}) JEPA world model."]
    if prov.get("env"):
        body.append(f"- Environment: `{prov['env']}`.")
    if encoder := _encoder_line(model_cfg):
        body.append(f"- Encoder: {encoder}.")
    if dataset.get("repo"):
        data = f"`{dataset['repo']}`"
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
) -> str:
    """Card and upload the export directory ``export_dir`` as the model
    ``name``; returns the commit.

    The export is copied into a staging directory, and that copy is what is
    verified, carded and uploaded — so a re-export running while the push runs
    cannot put files from two exports in one repo. Exactly three files are
    uploaded: ``model.safetensors``, ``config.json`` and a card generated from
    it, regenerated on every push so it cannot drift. Nothing uploaded names a
    local filesystem path: the staged ``config.json``'s dataset provenance is
    sanitized (a local dataset is named by its last path component alone) and
    the card and config are scanned for local-path markers before anything is
    sent. ``results`` — a ``ja bench table --format json`` output — is quoted
    in the card only after its checkpoint identity names these weights. A repo
    that already exists keeps its visibility, so a public one is refused unless
    ``private=False`` says that is intended."""
    _check_name(name)  # what fetch will accept later
    _check_license(license_id)  # before any upload, card or not
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    src = Path(export_dir)
    if not src.is_dir():
        raise FileNotFoundError(src)
    # the staging copy: what is verified, carded and uploaded is one snapshot
    # of the export, not the live directory a re-export may be replacing
    stage = src.parent / f".{src.name}.partial"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        for file_name in (WEIGHTS_FILE, CONFIG_FILE):
            source = src / file_name
            if not source.is_file():
                raise ValueError(f"{src} is not a complete export:\n  missing: {file_name}")
            shutil.copy2(source, stage / file_name)
        problems = _export_problems(stage)
        if problems:
            raise ValueError(f"{src} is not a complete export:\n  " + "\n  ".join(problems))
        # the uploaded config carries no local path; the sha256 map it records
        # covers model.safetensors, which sanitization does not touch
        config = json.loads((stage / CONFIG_FILE).read_text())
        prov = config.get("checkpoint")
        if isinstance(prov, dict) and prov.get("dataset") is not None:
            prov["dataset"] = _publishable_dataset(prov["dataset"])
            (stage / CONFIG_FILE).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        if results is not None:
            _check_results_identity(results, config)
        rid = repo_id(name)
        (stage / CARD).write_text(model_card(name, license_id, rid, config, results))
        _refuse_local_paths(
            {CARD: (stage / CARD).read_text(), CONFIG_FILE: (stage / CONFIG_FILE).read_text()}
        )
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

    p = sub.add_parser("model", help="publish and fetch exported models (jepa_agent.models.export)")
    msub = p.add_subparsers(dest="model_command", required=True)
    p = msub.add_parser("push", help="card and upload an export directory as a model repo")
    p.add_argument("dir", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--license", required=True, dest="license_id", help="SPDX id, e.g. mit")
    p.add_argument("--public", action="store_true", help="a public repo (default: private)")
    p.add_argument("--message", default=None)
    p.add_argument(
        "--results",
        type=Path,
        default=None,
        help="a bench table --format json output, quoted in the card",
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
    if args.command == "model":
        if args.model_command == "push":
            results = None if args.results is None else json.loads(args.results.read_text())
            print(
                push_model(
                    args.dir, args.name, args.license_id, not args.public, args.message, results
                )
            )
        else:
            print(fetch_model(args.name))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""Planning benchmarks: suite specs, submitted runs, per-run records, tables.

A suite spec (YAML) pins everything a number depends on: the planning entry
point and config, the dataset and its revision, the task file and the
checkpoint (both sha256-verified before anything is submitted — for an
``hf://`` checkpoint, a Hub model repo or a folder of one, the sha256 names
its ``model.safetensors``), and the
evaluation seeds. The task file may be a file in a Hub dataset
(``hf://<org>/<name>@<commit>/<path>``), and may name ``{seed}`` with one
sha256 per evaluation seed when each seed has its own tasks. A matrix file
holds many suites at once, and :func:`expand_matrix` writes one spec per
environment, task set, model and planner. The three path fields may name environment variables as
``${NAME}`` — a committed spec names no user's directories — expanded against
the submitting shell at ``run`` and never any other way; the manifest and the
run root's spec snapshot record both the original text and the expanded path,
and the tasks use the expanded paths, so no job depends on its own environment
for them. :func:`run_suite` turns one spec into one
``scripts/slurm/submit`` array, a task per seed, each in its own run
directory, and writes the spec into the run root as a snapshot whose digest
the manifest records — later edits to the original cannot change what a run
is judged against. An ``hf://`` dataset's revision is resolved to its immutable
commit before anything is submitted and every task's command line pins that
commit, so a revision that moves later cannot change what a run runs on or what
its record names; an ``hf://`` checkpoint is pinned the same way, and the
manifest's model block — repo and commit — rides into the record's provenance.
Each task line is :func:`begin` (re-verify the pins where
the task runs, stamp the execution provenance), the entry, :func:`end` (stamp
the end time and the dataset the manifest pinned at submit), then
:func:`write_record`, which writes a versioned ``record.json`` from the run's
``final_eval/*`` metrics, its resolved config, and that provenance — only what
the task itself wrote, so re-running it reproduces the same record. A field
that cannot be determined is recorded as ``{"unavailable": "<reason>"}``, never
guessed. :func:`build_table` aggregates one manifest's records — mean ± sample
SD over the seeds that recorded, with missing, duplicate and non-finite runs
listed, never averaged, each metric's gaps (the seeds whose record lacks it)
reported, and the checkpoint identity the records share echoed so a table
says which weights its numbers are — and against a baseline JSON adds
per-metric deltas and regression flags.

The CLI is ``python -m jepa_agent.bench`` (``bin/ja bench``); ``run`` and the
task-time commands work from the checkout root, like the Slurm launcher. This
module imports no torch, so it works from a core install.
"""

import argparse
import csv
import io
import json
import logging
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard, cast

from omegaconf import OmegaConf

from jepa_agent.hub import (
    HF_PREFIX,
    WEIGHTS_FILE,
    HubRef,
    commit_of,
    is_hub_path,
    lfs_sha256,
    resolve_hub_file,
    resolve_model_path,
    sha256_file,
    split_model_path,
)

#: the schema version of the manifest, the execution provenance and the
#: record; bump on incompatible changes
SCHEMA = 1
RECORD_NAME = "record.json"
MANIFEST_NAME = "manifest.json"
#: the immutable spec a run root holds, its ${NAME} paths already expanded;
#: tasks and record read it, never the (mutable) spec that was submitted
SNAPSHOT_NAME = "spec.yaml"
#: in ``tasks.file``, the placeholder a per-seed task file names its seed with
SEED_FIELD = "{seed}"
#: what a task writes before its entry starts (begin) and after it returns (end)
PROVENANCE_NAME = "provenance.json"
#: the Slurm options a spec's `sbatch:` list replaces; planning evals need one GPU
DEFAULT_SBATCH = ["--gres=gpu:1", "--time=4:00:00"]
#: a sha256 file digest, as the spec pins and the provenance carry
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
#: a Hub commit id — a git sha1, not a file digest
_HEX40 = re.compile(r"[0-9a-fA-F]{40}")
#: the spec path fields whose ``${NAME}`` text is expanded at submit; the
#: sha256 digests still pin exactly which files are used
_EXPANSION_FIELDS = ("dataset.data_path", "tasks.file", "checkpoint.path")
#: one ``${NAME}`` to expand — uppercase names only — or a lone ``$`` that is
#: not one
_EXPANSION = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}|\$")
#: overrides bench itself sets from the spec; a spec setting them would fight the pin
_MANAGED_KEYS = (
    "ckpt_path",
    "seed",
    "hydra.run.dir",
    "task_source",
    "task_spec_path",
    "dataset.data_path",
)
_SPEC_KEYS = (
    "suite",
    "entry",
    "config",
    "overrides",
    "dataset",
    "tasks",
    "checkpoint",
    "eval_seeds",
    "sbatch",
    "expanded_from",
)
#: the sbatch options a spec may set: resources and scheduling only. Anything
#: else could change what runs — a second ``--commands`` would replace the
#: generated tasks — or fight the launcher's own flags.
SBATCH_OPTIONS = frozenset(
    {
        "account",
        "comment",
        "constraint",
        "cpus-per-task",
        "gres",
        "mem",
        "nodes",
        "ntasks",
        "partition",
        "qos",
        "reservation",
        "time",
    }
)
#: the one-letter spellings of the allowed options (sbatch accepts both)
SBATCH_SHORT = {
    "A": "account",
    "C": "constraint",
    "N": "nodes",
    "c": "cpus-per-task",
    "n": "ntasks",
    "p": "partition",
    "q": "qos",
    "t": "time",
}


class BenchError(Exception):
    """A bench command cannot proceed; the message says why."""


def _unavailable(reason: str) -> dict[str, str]:
    return {"unavailable": reason}


def _is_number(value: Any) -> TypeGuard[int | float]:
    """A finite real number: a JSON bool counts as an int in Python and NaN and
    infinity as floats, so none of them is a number here."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class SuiteSpec:
    """One benchmark suite, straight from its YAML (issue #76's spec)."""

    suite: str
    entry: str
    config: str
    overrides: list[str]
    data_path: str
    revision: str | None
    #: the task file; ``{seed}`` in it stands for the evaluation seed
    task_file: str
    #: one digest for one file, or one per seed (keyed by the seed's text) for
    #: a ``{seed}`` file
    task_sha256: str | dict[str, str]
    ckpt_path: str
    ckpt_sha256: str
    eval_seeds: list[int]
    sbatch: list[str] = field(default_factory=lambda: list(DEFAULT_SBATCH))
    #: the ``${NAME}`` text each path field had before ``run`` expanded it,
    #: keyed by field name — empty when the spec's paths name no variables
    expanded_from: dict[str, str] = field(default_factory=dict)


def _normalized_sbatch(options: list[str]) -> list[str]:
    """Validate a spec's sbatch options and normalize each to one
    ``--name=value`` token. Only resource and scheduling options are allowed —
    a spec must not reach the launcher's own flags or anything else that
    changes what runs — and a single token per option keeps a value that looks
    like an option a value: submit would read ``--comment --dry-run`` as its
    own dry-run flag."""
    out: list[str] = []
    i = 0
    while i < len(options):
        option = options[i]
        if option.startswith("--"):
            name, eq, value = option[2:].partition("=")
            if name not in SBATCH_OPTIONS:
                raise BenchError(
                    f"sbatch option {option!r} is not allowed; a spec sets resource and "
                    f"scheduling options only: {', '.join(sorted(SBATCH_OPTIONS))}"
                )
            if not eq:
                i += 1  # the value is not itself an option; take it as it is
                if i == len(options):
                    raise BenchError(f"sbatch option {option!r} needs a value")
                value = options[i]
            out.append(f"--{name}={value}")
        elif option.startswith("-") and len(option) > 1:
            letter = option[1]
            if letter not in SBATCH_SHORT:
                raise BenchError(
                    f"sbatch option {option!r} is not allowed; a spec sets resource and "
                    f"scheduling options only: {', '.join(sorted(SBATCH_OPTIONS))}"
                )
            value = option[2:]  # -t4:00:00 carries its own value
            if not value:  # -t 4:00:00
                i += 1
                if i == len(options):
                    raise BenchError(f"sbatch option {option!r} needs a value")
                value = options[i]
            out.append(f"--{SBATCH_SHORT[letter]}={value}")
        else:
            raise BenchError(f"sbatch option {option!r} is not an option name")
        i += 1
    return out


def _expand_env(
    where: str, value: str, expanded_from: dict[str, str], bad: Callable[[str], BenchError]
) -> str:
    """Expand ``${NAME}`` in one spec path against the environment: a committed
    spec names no user's directories, so the paths name variables each user's
    env.sh sets. An unset or empty variable, and a ``$`` that is not part of a
    ``${NAME}``, refuse the spec — no other expansion exists — and the original
    text is recorded in ``expanded_from`` when any was expanded. An ``hf://``
    path names a repo, not a file, and is left as it is."""
    if value.startswith(HF_PREFIX):
        return value
    out: list[str] = []
    at = 0
    for match in _EXPANSION.finditer(value):
        name = match.group(1)
        if name is None:
            raise bad(
                f"{where} has a '$' that is not part of a ${{NAME}}: {value!r}; "
                "only ${NAME} is expanded — never $NAME, ~ or a command"
            )
        replacement = os.environ.get(name)
        if not replacement:
            raise bad(f"{where} needs ${{{name}}}, which is unset or empty — set it in env.sh")
        out.append(value[at : match.start()])
        out.append(replacement)
        at = match.end()
    if not out:
        return value
    expanded_from[where] = value
    out.append(value[at:])
    return "".join(out)


def load_spec(path: Path | str, *, expand: bool = False) -> SuiteSpec:
    """Read and validate a suite spec; every problem is a clear :class:`BenchError`.

    ``expand`` (the submitting side of ``run``) resolves each ``${NAME}`` in the
    three path fields against this process's environment; without it the paths
    are taken as they stand, which is how a run root's snapshot — already
    expanded — loads."""
    path = Path(path)
    try:
        raw = OmegaConf.to_container(OmegaConf.load(path))
    except Exception as err:  # a missing file, or YAML this cannot parse
        raise BenchError(f"cannot read the suite spec {path}: {err}") from err
    if not isinstance(raw, dict):
        raise BenchError(f"{path}: the suite spec must be a YAML mapping")

    def bad(message: str) -> BenchError:
        return BenchError(f"{path}: {message}")

    unknown = sorted(set(raw) - set(_SPEC_KEYS))
    if unknown:
        raise bad(f"unknown field(s) {unknown}; expected one of {list(_SPEC_KEYS)}")

    def str_field(name: str) -> str:
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise bad(f"{name} must be a non-empty string")
        return value

    def sub(name: str, keys: dict[str, bool]) -> dict[str, Any]:
        """A nested mapping; ``keys`` marks which of its fields are required."""
        value = raw.get(name)
        if not isinstance(value, dict):
            raise bad(f"{name} must be a mapping")
        unknown = sorted(set(value) - set(keys))
        if unknown:
            raise bad(f"{name} has unknown field(s) {unknown}; expected one of {list(keys)}")
        for key, required in keys.items():
            if required and key not in value:
                raise bad(f"{name}.{key} is missing")
        return value

    suite = str_field("suite")
    if "/" in suite or suite.startswith("."):
        raise bad("suite must be one path segment: it names a directory under the bench root")
    entry = str_field("entry")
    config = str_field("config")

    overrides = raw.get("overrides")
    if not isinstance(overrides, list) or not all(
        isinstance(o, str) and o.strip() for o in overrides
    ):
        raise bad("overrides must be a list of strings")
    for override in overrides:
        key = re.sub(r"^(\+\+?|~)?", "", override.strip())  # strip hydra's group prefixes
        for managed in _MANAGED_KEYS:
            if key == managed or key.startswith(managed + "=") or key.startswith(managed + "."):
                raise bad(f"override {override!r} sets {managed}, which bench pins from the spec")

    def digest(where: str, value: Any) -> str:
        # YAML reads an unquoted all-digit digest as an int, hence "quoted"
        if not isinstance(value, str) or not _HEX64.fullmatch(value):
            raise bad(f"{where} must be a quoted 64-hex-character sha256 string")
        return value.lower()

    dataset = sub("dataset", {"data_path": True, "revision": False})
    data_path = dataset.get("data_path")
    if not isinstance(data_path, str) or not data_path.strip():
        raise bad("dataset.data_path must be a non-empty string")
    revision = dataset.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise bad("dataset.revision must be a non-empty string or null")

    tasks = sub("tasks", {"file": True, "sha256": True})
    task_file = tasks.get("file")
    if not isinstance(task_file, str) or not task_file.strip():
        raise bad("tasks.file must be a non-empty string")
    checkpoint = sub("checkpoint", {"path": True, "sha256": True})
    ckpt_path = checkpoint.get("path")
    if not isinstance(ckpt_path, str) or not ckpt_path.strip():
        raise bad("checkpoint.path must be a non-empty string")

    # What a snapshot records: the ${NAME} text each path field was expanded
    # from, kept as it is when a snapshot is read again.
    expanded_from = raw.get("expanded_from", {})
    if not isinstance(expanded_from, dict) or not all(
        isinstance(name, str) and isinstance(text, str) and text.strip()
        for name, text in expanded_from.items()
    ):
        raise bad("expanded_from must map path fields to the ${NAME} text they came from")
    unknown = sorted(set(expanded_from) - set(_EXPANSION_FIELDS))
    if unknown:
        raise bad(
            f"expanded_from names unknown field(s) {unknown}; "
            f"expected one of {list(_EXPANSION_FIELDS)}"
        )
    if expand:
        data_path = _expand_env("dataset.data_path", data_path, expanded_from, bad)
        task_file = _expand_env("tasks.file", task_file, expanded_from, bad)
        ckpt_path = _expand_env("checkpoint.path", ckpt_path, expanded_from, bad)
    if is_hub_path(task_file):
        # The planning entry downloads the file again from this address, after
        # its digest was checked: only a commit keeps the two the same file.
        repo_name = task_file[len("hf://") :].split("/", 2)[1:2]
        commit = repo_name[0].partition("@")[2] if repo_name else ""
        if not _HEX40.fullmatch(commit):
            raise bad(
                "an hf:// tasks.file must name a full commit, "
                f"hf://<org>/<name>@<40-hex commit>/<file>, got {task_file!r}"
            )

    # One revision authority: dataset.revision. Set, it is written into an
    # hf:// data path (and must agree with any revision already there);
    # unset, a revision pinned in the data path is the one recorded.
    if data_path.startswith(HF_PREFIX):
        try:
            ref = HubRef.parse(data_path)
            if revision is not None:
                if ref.revision is not None and ref.revision != revision:
                    raise bad(
                        f"dataset.revision {revision!r} conflicts with the {ref.revision!r} in "
                        "dataset.data_path; pin the revision in one place"
                    )
                data_path = str(HubRef(ref.repo_id, revision, ref.folder))
            else:
                revision = ref.revision
        except ValueError as err:
            raise bad(f"dataset.data_path: {err}") from err

    seeds = raw.get("eval_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise bad("eval_seeds must be a non-empty list of integers")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise bad("eval_seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise bad("eval_seeds repeats a seed")

    # One task file for every seed, or — with {seed} in its name — one per
    # seed, each with its own digest.
    pinned = tasks["sha256"]
    task_sha256: str | dict[str, str]
    if SEED_FIELD in task_file:
        if not isinstance(pinned, dict):
            raise bad(
                f"tasks.file names {SEED_FIELD}, so tasks.sha256 must map each "
                "evaluation seed to its file's digest"
            )
        by_seed = {str(seed): value for seed, value in pinned.items()}
        expected = sorted(str(seed) for seed in seeds)
        if sorted(by_seed) != expected:
            raise bad(f"tasks.sha256 pins seeds {sorted(by_seed)}; eval_seeds are {expected}")
        task_sha256 = {
            seed: digest(f"tasks.sha256.{seed}", value) for seed, value in by_seed.items()
        }
    elif isinstance(pinned, dict):
        raise bad(f"tasks.sha256 is per seed, so tasks.file must name {SEED_FIELD}")
    else:
        task_sha256 = digest("tasks.sha256", pinned)

    sbatch = raw.get("sbatch", None)
    if sbatch is None:
        sbatch = list(DEFAULT_SBATCH)
    elif not isinstance(sbatch, list) or not all(isinstance(o, str) for o in sbatch):
        raise bad(
            "sbatch must be a list of strings "
            "(quote times like '4:00:00': YAML reads those as numbers)"
        )

    # What ends up in a commands file: one task per line, so no line breaks in
    # any of it, and no single quotes in the values bench quotes for hydra.
    def carryable(where: str, value: str, *, quoted: bool) -> None:
        if "\n" in value or "\r" in value:
            raise bad(f"{where} must not contain a line break: {value!r}")
        if quoted and "'" in value:
            raise bad(f"{where} must not contain a single quote: {value!r}")

    carryable("suite", suite, quoted=True)  # it names a directory under the bench root
    carryable("entry", entry, quoted=False)
    carryable("config", config, quoted=False)
    carryable("dataset.data_path", data_path, quoted=True)
    carryable("tasks.file", task_file, quoted=True)
    carryable("checkpoint.path", ckpt_path, quoted=True)
    for override in overrides:
        carryable(f"override {override!r}", override, quoted=False)
    for option in sbatch:
        carryable(f"sbatch option {option!r}", option, quoted=False)
    sbatch = _normalized_sbatch(sbatch)

    return SuiteSpec(
        suite=suite,
        entry=entry,
        config=config,
        overrides=list(overrides),
        data_path=data_path,
        revision=revision,
        task_file=task_file,
        task_sha256=task_sha256,
        ckpt_path=ckpt_path,
        ckpt_sha256=digest("checkpoint.sha256", checkpoint["sha256"]),
        eval_seeds=list(seeds),
        sbatch=list(sbatch),
        expanded_from=dict(expanded_from),
    )


def _write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as JSON through a unique temp file in the destination's
    directory, so a reader never sees half of it and concurrent writers cannot
    collide; the temp file is removed if the write fails."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    """Read JSON, with the path in every failure message."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as err:
        raise BenchError(f"no {path}") from err
    except (OSError, ValueError) as err:
        raise BenchError(f"cannot read {path}: {err}") from err


def _git(checkout: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _commit(checkout: Path) -> dict[str, Any]:
    """The checkout's commit at the moment this runs. Best-effort: the image
    may carry no git, and nothing here is a snapshot of the code (issue #76's
    open question)."""
    sha = _git(checkout, "rev-parse", "HEAD")
    status = _git(checkout, "status", "--porcelain")
    return {
        "sha": sha if sha else _unavailable("git rev-parse HEAD failed in the checkout"),
        "dirty": status != ""
        if status is not None
        else _unavailable("git status failed in the checkout"),
        "best_effort": True,
    }


def _file_sha(path: Path) -> str | dict[str, str]:
    return sha256_file(path) if path.is_file() else _unavailable(f"no {path}")


def _image_from_env() -> dict[str, Any]:
    """The image the job runs, from the job's own environment: the reference
    the launcher resolved at submit time (``JEPA_IMAGE``) and the SIF it
    executes (``SIF``) — what actually ran, not what the checkout says now."""
    return {
        "ref": os.environ.get("JEPA_IMAGE")
        or _unavailable("JEPA_IMAGE is not set: not submitted through scripts/slurm/submit"),
        "sif": os.environ.get("SIF") or _unavailable("SIF is not set"),
    }


def _bench_root(bench_dir: Path | None) -> Path:
    if bench_dir is not None:
        return Path(bench_dir).resolve()
    if os.environ.get("BENCH_DIR"):
        return Path(os.environ["BENCH_DIR"]).resolve()
    if os.environ.get("SCRATCH"):
        return (Path(os.environ["SCRATCH"]) / "jepa-bench").resolve()
    raise BenchError("nowhere to put runs: set BENCH_DIR (or $SCRATCH) to a scratch path")


def _verify(what: str, path: Path, expected: str) -> None:
    if not path.is_file():
        raise BenchError(f"{what} does not exist: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise BenchError(f"{what} {path} fails its pin: sha256 {actual}, expected {expected}")


def _task_file(spec: SuiteSpec, checkout: Path, seed: int) -> str:
    """The task file a seed's run reloads, as the planning entry takes it: an
    ``hf://`` file as it stands, a local one under the checkout."""
    name = spec.task_file.replace(SEED_FIELD, str(seed))
    return name if is_hub_path(name) else str(checkout / name)


def _task_sha256(spec: SuiteSpec, seed: int) -> str:
    pinned = spec.task_sha256
    return pinned if isinstance(pinned, str) else pinned[str(seed)]


def _verify_tasks(spec: SuiteSpec, checkout: Path, seed: int) -> None:
    """A seed's task file against its pin. An ``hf://`` file — one small file
    of a dataset repo — is fetched into the Hub cache first."""
    name = _task_file(spec, checkout, seed)
    try:
        local = resolve_hub_file(name)
    except Exception as err:  # no network, no access, or no such file in the repo
        raise BenchError(f"cannot fetch the task file {name}: {err}") from err
    _verify("task file", local, _task_sha256(spec, seed))


def _override(key: str, where: str, value: str) -> str:
    """One hydra override for a value bench generated: the value quoted as one
    literal hydra string (a comma must not become a sweep, a bracket a list),
    the word then quoted for the shell."""
    if "'" in value:
        raise BenchError(f"{where} must not contain a single quote: {value!r}")
    return shlex.quote(f"{key}='{value}'")


def task_command(
    spec: SuiteSpec, checkout: Path, seed: int, run_dir: Path, data_path: str, ckpt_path: str
) -> str:
    """The one line per array task: begin (re-verify the pins, stamp the
    execution provenance), run the planning entry into the run's directory,
    then end and record — each step only if the one before it succeeded. The
    dataset is ``data_path`` and the checkpoint ``ckpt_path``: the spec's, with
    an ``hf://`` one's revision already resolved to its immutable commit."""
    q = shlex.quote
    return " ".join(
        [
            "python",
            "-m",
            "jepa_agent.bench",
            "begin",
            "--run",
            q(str(run_dir)),
            "&&",
            "python",
            q(spec.entry),
            q(f"--config-name={spec.config}"),
            *[q(override) for override in spec.overrides],
            _override("ckpt_path", "checkpoint.path", ckpt_path),
            "task_source=file",
            _override("task_spec_path", "tasks.file", _task_file(spec, checkout, seed)),
            _override("dataset.data_path", "dataset.data_path", data_path),
            f"seed={seed}",
            _override("hydra.run.dir", "the run directory", str(run_dir)),
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "end",
            "--run",
            q(str(run_dir)),
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "record",
            "--run",
            q(str(run_dir)),
        ]
    )


def _job_ids(submit_stdout: str) -> list[str]:
    """The submitted array's job id: the last line matching ``<id>[;<cluster>]``,
    which is the one the real ``sbatch`` prints under ``--parsable`` (submit's
    own echoes all start with ``sbatch``, a number of commands, or the commands;
    a stale venv makes submit queue a prep job first, so an earlier id line can
    precede the array's)."""
    ids = [
        match.group(1)
        for line in submit_stdout.splitlines()
        if (match := re.fullmatch(r"(\d+)(;\S*)?", line.strip()))
    ]
    return ids[-1:]


def _pinned_commit(ref: HubRef, what: str, repo_type: str = "dataset") -> str:
    """The immutable commit ``ref``'s revision names, as the Hub says, for a
    revision the caller needs pinned: a revision that already is a commit id is
    its own answer, with no Hub call, so a commit-pinned spec still resolves
    offline."""
    if ref.revision is not None and _HEX40.fullmatch(ref.revision):
        return ref.revision.lower()
    try:
        commit = commit_of(ref.repo_id, ref.revision, repo_type=repo_type).lower()
    except Exception as err:  # no network, no access, or no such revision
        raise BenchError(f"cannot resolve the {what} revision of {ref}: {err}") from err
    if not _HEX40.fullmatch(commit):
        raise BenchError(f"the Hub names {commit!r} for {ref}, which is not a commit id")
    return commit


def _pinned_dataset(spec: SuiteSpec) -> tuple[str, dict[str, Any]]:
    """The data path every task runs on, and the dataset provenance the manifest
    records: an ``hf://`` revision — a tag, a branch or a commit, the repo's
    default branch when the spec pins none — is resolved to its immutable
    commit here, once, before anything is submitted, so a revision that moves
    later cannot change what a run runs on or what its record names. A local
    path is carried as it is, its revision unverified."""
    revision = (
        spec.revision if spec.revision is not None else _unavailable("not pinned in the spec")
    )
    if not is_hub_path(spec.data_path):
        return spec.data_path, {
            "revision": revision,
            "commit": _unavailable("local data path: the revision is not verified"),
        }
    ref = HubRef.parse(spec.data_path)
    commit = _pinned_commit(ref, "dataset")
    return str(HubRef(ref.repo_id, commit, ref.folder)), {"revision": revision, "commit": commit}


def _pinned_checkpoint(spec: SuiteSpec, checkout: Path) -> tuple[str, dict[str, str] | None]:
    """The checkpoint path every task loads, and the model provenance the
    manifest records. An ``hf://`` checkpoint names a Hub model repo: its
    revision is resolved to its immutable commit here, once, and the spec's
    sha256 — it names the repo's ``model.safetensors`` — is checked against
    the digest the Hub records for that file at that commit, with nothing
    downloaded, so submit stays light on a login node; the task re-hashes the
    real file where it runs. A local path is verified as it stands and
    carries no repo."""
    if not is_hub_path(spec.ckpt_path):
        _verify("checkpoint", checkout / spec.ckpt_path, spec.ckpt_sha256)
        return str(checkout / spec.ckpt_path), None
    try:
        ref, folder = split_model_path(spec.ckpt_path)
    except ValueError as err:
        raise BenchError(f"checkpoint.path: {err}") from err
    commit = _pinned_commit(ref, "model", repo_type="model")
    pinned = str(HubRef(ref.repo_id, commit)) + (f"/{folder}" if folder else "")
    weights = f"{folder}/{WEIGHTS_FILE}" if folder else WEIGHTS_FILE
    try:
        actual = lfs_sha256(ref.repo_id, commit, weights)
    except Exception as err:  # no network, no access, or no digest for the file there
        raise BenchError(f"cannot verify the pin of checkpoint {ref}: {err}") from err
    if actual != spec.ckpt_sha256:
        raise BenchError(
            f"checkpoint {ref} fails its pin: {WEIGHTS_FILE} sha256 {actual}, "
            f"expected {spec.ckpt_sha256}"
        )
    model = {"repo": ref.repo_id, "commit": commit}
    if folder:  # a repo of several models: the folder says which one
        model["path"] = folder
    return pinned, model


def _snapshot_text(spec: SuiteSpec) -> str:
    """The spec as its run-root snapshot: the same fields with every
    ``${NAME}`` path already expanded, and the text each was expanded from
    recorded beside them. A task reads the expanded paths, so it never depends
    on its own environment, and both texts stay readable after the submitted
    spec is edited or gone."""
    return OmegaConf.to_yaml(
        OmegaConf.create(
            {
                "suite": spec.suite,
                "entry": spec.entry,
                "config": spec.config,
                "overrides": list(spec.overrides),
                "dataset": {"data_path": spec.data_path, "revision": spec.revision},
                "tasks": {"file": spec.task_file, "sha256": spec.task_sha256},
                "checkpoint": {"path": spec.ckpt_path, "sha256": spec.ckpt_sha256},
                "eval_seeds": list(spec.eval_seeds),
                "sbatch": list(spec.sbatch),
                "expanded_from": dict(spec.expanded_from),
            }
        )
    )


def run_suite(
    spec_path: Path,
    *,
    bench_dir: Path | None = None,
    dry_run: bool = False,
    max_parallel: int | None = None,
) -> Path:
    """Verify the spec's pins, then submit one array, a task per evaluation seed.

    An ``hf://`` dataset is resolved to its immutable commit here, before
    anything is submitted, and every task's command line pins that commit. The
    spec — its ``${NAME}`` paths expanded against this shell, so a job never
    depends on its own environment for them — is written into the run root as
    an immutable snapshot (its digest in the manifest) and ``commands.txt`` and
    ``manifest.json`` are written under ``<bench root>/<suite>/<stamp>/`` — the
    whole manifest before submitting, so a task the scheduler starts the moment
    the array exists finds the manifest its begin needs, its job ids filled in
    by an atomic replace once submit answers. The launcher receives the
    resolved bench root as ``BENCH_DIR``, so it binds exactly the directory the
    runs use. ``max_parallel`` caps the array's concurrency — a launch-time
    choice, so no spec field carries it — and the manifest records it. Returns
    the manifest's path."""
    if max_parallel is not None and max_parallel < 1:
        raise BenchError(f"--max-parallel must be positive, not {max_parallel}")
    spec = load_spec(spec_path, expand=True)
    spec_path = spec_path.resolve()
    checkout = Path.cwd()
    if not (checkout / "scripts" / "slurm" / "submit").is_file():
        raise BenchError(f"run from the checkout root: no scripts/slurm/submit under {checkout}")
    if not (checkout / spec.entry).is_file():
        raise BenchError(f"entry point does not exist: {checkout / spec.entry}")
    for seed in spec.eval_seeds:
        _verify_tasks(spec, checkout, seed)
    ckpt_path, model = _pinned_checkpoint(spec, checkout)
    data_path, dataset = _pinned_dataset(spec)

    bench_root = _bench_root(bench_dir)
    if not (spec_path.is_relative_to(checkout) or spec_path.is_relative_to(bench_root)):
        raise BenchError(
            f"the spec must live in the checkout or under the bench root {bench_root}: {spec_path}"
        )
    if any(ch in str(bench_root) for ch in "\n\r'"):
        raise BenchError(f"the bench root must be one line without single quotes: {bench_root!r}")

    root = bench_root / spec.suite
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_root = root / stamp
    suffix = 2
    while run_root.exists():  # a rerun in the same second gets its own root
        run_root = root / f"{stamp}-{suffix}"
        suffix += 1
    commands = run_root / "commands.txt"
    snapshot = run_root / SNAPSHOT_NAME
    run_dirs = {seed: run_root / f"seed{seed}" for seed in spec.eval_seeds}
    for run_dir in run_dirs.values():
        run_dir.mkdir(parents=True)
    snapshot.write_text(_snapshot_text(spec))
    commands.write_text(
        "".join(
            task_command(spec, checkout, seed, run_dir, data_path, ckpt_path) + "\n"
            for seed, run_dir in run_dirs.items()
        )
    )

    submit = [
        "bash",
        "scripts/slurm/submit",
        *(["--dry-run"] if dry_run else []),
        *(["--max-parallel", str(max_parallel)] if max_parallel is not None else []),
        "--commands",
        str(commands),
        "--output",
        f"{run_root}/slurm-%A_%a.out",
        "--parsable",
        *spec.sbatch,
    ]
    manifest = {
        "schema": SCHEMA,
        "suite": spec.suite,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "spec_snapshot": str(snapshot),
        "spec_sha256": sha256_file(snapshot),
        "spec": asdict(spec),
        "dataset": dataset,
        "model": model,  # present when the spec's checkpoint is an hf:// model
        "expected_seeds": spec.eval_seeds,
        "runs": [{"seed": seed, "dir": str(dir_)} for seed, dir_ in run_dirs.items()],
        "job_ids": _unavailable("pending: submit has not returned yet"),
        "commit": _commit(checkout),
        "commands": str(commands),
        "max_parallel": max_parallel,
    }
    path = run_root / MANIFEST_NAME
    _write_json(path, manifest)
    # the launcher binds $BENCH_DIR into the container: hand it the resolved
    # root these runs use, whatever env.sh set or left unset
    env = {**os.environ, "BENCH_DIR": str(bench_root)}
    result = subprocess.run(submit, cwd=checkout, text=True, capture_output=True, env=env)
    if result.returncode != 0:
        manifest["job_ids"] = _unavailable(
            f"submit failed ({result.returncode}): no array was submitted"
        )
        _write_json(path, manifest)
        raise BenchError(f"submit failed ({result.returncode}):\n{result.stderr}{result.stdout}")
    print(result.stdout, end="")

    unparsed_id = False
    if dry_run:
        job_ids: Any = _unavailable("dry run: nothing was submitted")
    else:
        job_ids = _job_ids(result.stdout)
        if not job_ids:
            # the array is queued whatever the output said; keep everything but
            # the id, rather than losing the manifest too
            job_ids = _unavailable("no job id in submit's output")
            unparsed_id = True
    manifest["job_ids"] = job_ids
    _write_json(path, manifest)
    if unparsed_id:
        raise BenchError(
            f"no job id in submit's output:\n{result.stdout}the runs are queued and the "
            f"manifest is {path}"
        )
    return path


# -- a matrix of suites ---------------------------------------------------------------

_MATRIX_KEYS = (
    "name",
    "entry",
    "config",
    "overrides",
    "eval_seeds",
    "sbatch",
    "planners",
    "envs",
)
_MATRIX_ENV_KEYS = ("overrides", "dataset", "tasks", "models")
#: one cell's name part: it lands in a suite name, which names a directory
_MATRIX_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


#: in a matrix folder, the file that holds everything but the environments
MATRIX_COMMON = "common.yaml"


def _read_matrix_folder(folder: Path, read: Any) -> dict[str, Any]:
    """A matrix kept as a folder, as the one mapping a matrix file holds."""
    common_path = folder / MATRIX_COMMON
    if not common_path.is_file():
        raise BenchError(f"{folder}: a matrix folder needs a {MATRIX_COMMON}")
    common = read(common_path)
    if not isinstance(common, dict):
        raise BenchError(f"{common_path}: must be a mapping")
    if "envs" in common:
        raise BenchError(f"{common_path}: envs belong in the folder's other files")
    stray = sorted(path.name for path in folder.glob("*.yml"))
    if stray:
        raise BenchError(f"{folder}: a matrix folder reads *.yaml files; rename {stray}")
    envs: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for path in sorted(folder.glob("*.yaml")):
        if path.name == MATRIX_COMMON:
            continue
        cells = read(path)
        if not isinstance(cells, dict) or not cells:
            raise BenchError(f"{path}: must map environment names to their cells")
        for env, cell in cells.items():
            if env in _MATRIX_KEYS:
                raise BenchError(
                    f"{path}: {env} is shared by every suite, so it belongs in {MATRIX_COMMON}"
                )
            if env in envs:
                raise BenchError(f"{path}: {env} is already defined in {sources[env]}")
            envs[env] = cell
            sources[env] = path.name
    return {**common, "envs": envs}


def expand_matrix(
    matrix_path: Path, out_dir: Path | None = None, *, specs_root: Path | None = None
) -> list[Path]:
    """Write one suite spec per cell of a matrix into ``out_dir``, or into
    ``<specs_root>/<the matrix's name>`` when ``out_dir`` is not given.

    A matrix names what a set of suites shares — the entry, its config, the
    evaluation seeds, common overrides — and what varies: ``planners`` (a name
    and its overrides), and per environment its overrides, its dataset, its
    task sets (``tasks``: a name, and the ``file`` and ``sha256`` a spec's
    ``tasks`` takes) and its ``models`` (a name, and the ``path`` and
    ``sha256`` a spec's ``checkpoint`` takes). The suite of one cell is
    ``<name>-<env>-<tasks>-<model>-<planner>``, its overrides the common ones,
    then the environment's, then the planner's. A matrix is one YAML file, or
    a folder: ``common.yaml`` holds everything but ``envs``, and every other
    ``*.yaml`` in it maps environment names to their cells, read in file-name
    order. Every spec written is loaded
    back, so a matrix that expands is a set of valid specs; nothing on the Hub
    or on disk is checked here — ``run`` does that, per suite. Returns the
    spec paths, in the matrix's order."""
    matrix_path = Path(matrix_path)

    def read(path: Path) -> Any:
        try:
            return OmegaConf.to_container(OmegaConf.load(path))
        except Exception as err:  # a missing file, or YAML this cannot parse
            raise BenchError(f"cannot read the suite matrix {path}: {err}") from err

    # what a generated spec says it came from: a folder is named with its parent,
    # since every matrix folder may be called the same
    source = matrix_path.name
    if matrix_path.is_dir():
        raw = _read_matrix_folder(matrix_path, read)
        source = f"{matrix_path.resolve().parent.name}/{matrix_path.resolve().name}"
    else:
        raw = read(matrix_path)

    def bad(message: str) -> BenchError:
        return BenchError(f"{matrix_path}: {message}")

    def mapping(where: str, value: Any, keys: tuple[str, ...] | None = None) -> dict[str, Any]:
        if not isinstance(value, dict) or not value:
            raise bad(f"{where} must be a non-empty mapping")
        if keys is not None:
            unknown = sorted(set(value) - set(keys))
            if unknown:
                raise bad(f"{where} has unknown field(s) {unknown}; expected one of {list(keys)}")
            missing = [key for key in keys if key not in value]
            if missing:
                raise bad(f"{where} is missing {missing}")
        return value

    def names(where: str, value: Any) -> dict[str, Any]:
        cells = mapping(where, value)
        for name in cells:
            if not isinstance(name, str) or not _MATRIX_NAME.fullmatch(name):
                raise bad(
                    f"{where} name {name!r} must be letters, digits, '_', '.' and '-': "
                    "it becomes part of a suite name"
                )
        return cells

    def overrides(where: str, value: Any) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(o, str) for o in value):
            raise bad(f"{where} must be a list of strings")
        return list(value)

    raw = mapping("the matrix", raw, _MATRIX_KEYS)
    name = raw["name"]
    if not isinstance(name, str) or not _MATRIX_NAME.fullmatch(name):
        raise bad("name must be letters, digits, '_', '.' and '-'")
    common = overrides("overrides", raw["overrides"])
    planners = {
        planner: overrides(f"planners.{planner}", value)
        for planner, value in names("planners", raw["planners"]).items()
    }

    if out_dir is None:
        if specs_root is None:
            raise ValueError("expand_matrix needs out_dir or specs_root")
        out_dir = Path(specs_root) / name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for env, env_raw in names("envs", raw["envs"]).items():
        cell = mapping(f"envs.{env}", env_raw, _MATRIX_ENV_KEYS)
        env_overrides = overrides(f"envs.{env}.overrides", cell["overrides"])
        task_sets = names(f"envs.{env}.tasks", cell["tasks"])
        models = names(f"envs.{env}.models", cell["models"])
        for tasks, model, planner in (
            (tasks, model, planner)
            for tasks in task_sets
            for model in models
            for planner in planners
        ):
            suite = f"{name}-{env}-{tasks}-{model}-{planner}"
            spec = {
                "suite": suite,
                "entry": raw["entry"],
                "config": raw["config"],
                "overrides": [*common, *env_overrides, *planners[planner]],
                "dataset": cell["dataset"],
                "tasks": task_sets[tasks],
                "checkpoint": models[model],
                "eval_seeds": raw["eval_seeds"],
                "sbatch": raw["sbatch"],
            }
            path = out_dir / f"{suite}.yaml"
            if path in written:
                raise bad(
                    f"two cells are both named {suite}: names joined by '-' must not "
                    "collide (for example env a-b with tasks c, and env a with tasks b-c)"
                )
            path.write_text(
                f"# Generated from the matrix {source}: edit that, not this file.\n"
                + OmegaConf.to_yaml(OmegaConf.create(spec))
            )
            try:
                load_spec(path)
            except BenchError as err:
                raise bad(f"the {suite} cell is not a valid suite: {err}") from err
            written.append(path)
    return written


# -- the manifest a run answers to --------------------------------------------------


def _load_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest and check the shape every bench command relies on: which
    suite, which seeds were expected, and one directory per run."""
    manifest = _read_json(path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("runs"), list):
        raise BenchError(f"{path} is not a bench manifest")
    if manifest.get("schema") != SCHEMA:
        raise BenchError(f"{path} is manifest schema {manifest.get('schema')!r}, not {SCHEMA}")
    if not isinstance(manifest.get("suite"), str) or not manifest["suite"]:
        raise BenchError(f"{path} names no suite")
    seeds = manifest.get("expected_seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise BenchError(f"{path}: expected_seeds must be a list of distinct integers")
    dirs: set[Path] = set()
    for run in manifest["runs"]:
        if (
            not isinstance(run, dict)
            or isinstance(run.get("seed"), bool)
            or not isinstance(run.get("seed"), int)
            or not isinstance(run.get("dir"), str)
        ):
            raise BenchError(f"{path}: every run needs an integer seed and a directory")
        seed, where = run["seed"], run["dir"]
        if seed not in seeds:
            raise BenchError(f"{path}: run seed {seed} is not one of the expected seeds")
        resolved = Path(where).resolve()
        if resolved in dirs:
            raise BenchError(
                f"{path} lists {where} for two runs: one record cannot count for two seeds"
            )
        dirs.add(resolved)
    return manifest


def _manifest_for(run_dir: Path) -> tuple[dict[str, Any], Path]:
    """The manifest governing a run directory: the run root's, one level up."""
    path = run_dir.parent / MANIFEST_NAME
    if not path.is_file():
        raise BenchError(f"no {path}: {run_dir} is not a bench run directory")
    return _load_manifest(path), path


def _seed_of(manifest: dict[str, Any], run_dir: Path, manifest_path: Path) -> int:
    """The seed the manifest gives the run directory: a task must act on the
    run it was submitted as, not on a lookalike directory."""
    for run in manifest["runs"]:
        if Path(run["dir"]).resolve() == run_dir:
            return run["seed"]
    raise BenchError(f"{manifest_path} lists no run at {run_dir}")


def _snapshot_spec(manifest: dict[str, Any], manifest_path: Path) -> SuiteSpec:
    """The spec a run was submitted with: the run root's snapshot, digest
    checked against the manifest before anything in it is trusted."""
    where = manifest.get("spec_snapshot")
    if not isinstance(where, str) or not where:
        raise BenchError(f"{manifest_path} names no spec snapshot")
    path = Path(where)
    if not path.is_absolute():
        path = manifest_path.parent / path
    expected = manifest.get("spec_sha256")
    if not isinstance(expected, str):
        raise BenchError(f"{manifest_path} records no spec snapshot digest")
    _verify("spec snapshot", path, expected)
    spec = load_spec(path)
    if spec.suite != manifest["suite"]:
        raise BenchError(
            f"{path} is a {spec.suite} spec, but {manifest_path} runs the {manifest['suite']} suite"
        )
    return spec


# -- a task: begin, entry, end, record ----------------------------------------------


def _verify_checkpoint(
    spec: SuiteSpec, manifest: dict[str, Any], manifest_path: Path, checkout: Path
) -> None:
    """The checkpoint pin, re-verified where the task runs: a local file's
    digest, or — for an ``hf://`` checkpoint — the digest of
    ``model.safetensors`` in the commit the manifest pinned at submit (the
    sha256 the spec records names that file)."""
    if not is_hub_path(spec.ckpt_path):
        _verify("checkpoint", checkout / spec.ckpt_path, spec.ckpt_sha256)
        return
    model = manifest.get("model")
    if not isinstance(model, dict) or not model.get("repo") or not model.get("commit"):
        raise BenchError(
            f"{manifest_path} records no model: the run was not submitted through bench"
        )
    folder = model.get("path")
    local = resolve_model_path(
        str(HubRef(model["repo"], model["commit"])) + (f"/{folder}" if folder else "")
    )
    actual = sha256_file(local / WEIGHTS_FILE)
    if actual != spec.ckpt_sha256:
        raise BenchError(
            f"checkpoint {spec.ckpt_path} fails its pin: {WEIGHTS_FILE} sha256 {actual}, "
            f"expected {spec.ckpt_sha256}"
        )


def begin(run_dir: Path) -> Path:
    """Start a run's task: re-verify the pinned task file and checkpoint where
    the task runs (the queue may have waited while they changed), then stamp
    the run's execution provenance — what its record will claim, captured
    before the entry starts. Failing here fails the task, so nothing records."""
    run_dir = Path(run_dir).resolve()
    manifest, manifest_path = _manifest_for(run_dir)
    seed = _seed_of(manifest, run_dir, manifest_path)
    spec = _snapshot_spec(manifest, manifest_path)
    checkout = Path.cwd()
    _verify_tasks(spec, checkout, seed)
    _verify_checkpoint(spec, manifest, manifest_path, checkout)
    provenance = {
        "schema": SCHEMA,
        "seed": seed,
        "start": round(time.time(), 3),
        "commit": _commit(checkout),
        "uv_lock_sha256": _file_sha(checkout / "uv.lock"),
        "image": _image_from_env(),
        "task_sha256": _task_sha256(spec, seed),
        "checkpoint_sha256": spec.ckpt_sha256,
    }
    path = run_dir / PROVENANCE_NAME
    _write_json(path, provenance)
    return path


def end(run_dir: Path) -> Path:
    """Stamp a run's end time, immediately after its entry returned
    successfully, and with it the dataset it ran on — the revision the spec
    pinned and the commit it was resolved to at submit, read from the manifest
    the run was submitted with — and, when its checkpoint was a Hub model, the
    repo and commit that model was pinned to. All of it goes into the record as
    stamped here, never gathered again at record time, so a revision that
    moved since submit cannot change what the record names."""
    run_dir = Path(run_dir).resolve()
    manifest, manifest_path = _manifest_for(run_dir)
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or "revision" not in dataset or "commit" not in dataset:
        raise BenchError(
            f"{manifest_path} records no dataset: the run was not submitted through bench"
        )
    model = manifest.get("model")
    if not (model is None or isinstance(model, dict)):
        raise BenchError(f"{manifest_path} records a model that is not one")
    path = run_dir / PROVENANCE_NAME
    provenance = _read_json(path)
    if not isinstance(provenance, dict) or not _is_number(provenance.get("start")):
        raise BenchError(f"{path} has no start time: the run did not begin through bench")
    provenance["end"] = round(time.time(), 3)
    provenance["dataset"] = dataset
    provenance["model"] = model  # the Hub checkpoint, when the spec named one
    _write_json(path, provenance)
    return path


# -- record -------------------------------------------------------------------------


def _final_metrics(run_dir: Path) -> dict[str, Any]:
    """The run's ``final_eval/*`` metrics: the last ``logs.json`` line that has
    them (per-replan lines carry ``mpc/*`` instead)."""
    path = run_dir / "logs.json"
    if not path.is_file():
        raise BenchError(f"no {path}: the planning entry did not run in {run_dir}")
    final: dict[str, Any] | None = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as err:
            raise BenchError(f"malformed line in {path}: {line!r}") from err
        if isinstance(entry, dict) and any(k.startswith("final_eval/") for k in entry):
            final = {k: v for k, v in entry.items() if k.startswith("final_eval/")}
    if not final:
        raise BenchError(f"no final_eval/* metrics in {path}")
    return final


def _resolved_config(run_dir: Path) -> dict[str, Any] | None:
    """The run's resolved config, as hydra saved it in ``.hydra/config.yaml``."""
    path = run_dir / ".hydra" / "config.yaml"
    if not path.is_file():
        return None
    try:
        cfg = OmegaConf.load(path)
        try:
            resolved = OmegaConf.to_container(cfg, resolve=True)
        except Exception:  # an interpolation that no longer resolves: keep it verbatim
            resolved = OmegaConf.to_container(cfg, resolve=False)
    except Exception:
        return None
    return cast(dict[str, Any], resolved) if isinstance(resolved, dict) else None


def _execution_provenance(run_dir: Path, seed: int) -> dict[str, Any]:
    """The provenance the task stamped, plus the wall time between its start
    and end: the record's provenance is read from this file, never gathered
    again at record time."""
    path = run_dir / PROVENANCE_NAME
    provenance = _read_json(path)
    if not isinstance(provenance, dict) or provenance.get("schema") != SCHEMA:
        raise BenchError(f"{path} is not execution provenance from a bench task")
    stamped = provenance.get("seed")
    if isinstance(stamped, bool) or not isinstance(stamped, int) or stamped != seed:
        raise BenchError(f"{path} stamps seed {stamped!r}, not {seed}: wrong run directory")
    start, ended = provenance.get("start"), provenance.get("end")
    if not (_is_number(start) and _is_number(ended)):
        raise BenchError(f"{path} has no start and end time: the entry did not run through bench")
    if ended < start:
        raise BenchError(f"{path} ends before it starts")
    dataset = provenance.get("dataset")
    if not isinstance(dataset, dict) or "revision" not in dataset or "commit" not in dataset:
        raise BenchError(f"{path} stamps no dataset: the run did not end through bench")
    out = dict(provenance)
    out["wall_time_s"] = round(ended - start, 3)
    return out


def write_record(run_dir: Path) -> Path:
    """Write ``<run_dir>/record.json``: the run's metrics, resolved config and
    the execution provenance its task stamped. Everything it reports comes
    from the run directory and its manifest's snapshot, so running it again
    reproduces the same record."""
    run_dir = Path(run_dir).resolve()
    manifest, manifest_path = _manifest_for(run_dir)
    seed = _seed_of(manifest, run_dir, manifest_path)
    spec = _snapshot_spec(manifest, manifest_path)
    config = _resolved_config(run_dir)
    if config is None:
        raise BenchError(f"{run_dir} has no resolved config, so seed {seed} cannot be verified")
    config_seed = config.get("seed")
    if isinstance(config_seed, bool) or not isinstance(config_seed, int):
        raise BenchError(
            f"{run_dir}: the resolved config has no integer seed to verify against {seed}"
        )
    if config_seed != seed:
        raise BenchError(f"{run_dir} ran with seed {config_seed}, not {seed}: wrong run directory")
    provenance = _execution_provenance(run_dir, seed)
    record = {
        "schema": SCHEMA,
        "suite": spec.suite,
        "seed": seed,
        "run_dir": str(run_dir),
        "metrics": _final_metrics(run_dir),
        "config": config,
        "provenance": {
            "commit": provenance["commit"],
            "uv_lock_sha256": provenance["uv_lock_sha256"],
            "image": provenance["image"],
            "dataset": provenance["dataset"],
            "model": provenance.get("model"),  # the Hub checkpoint, when it was one
            "task_sha256": provenance["task_sha256"],
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "eval_seed": seed,
            "wall_time_s": provenance["wall_time_s"],
        },
    }
    path = run_dir / RECORD_NAME
    _write_json(path, record)
    return path


# -- table --------------------------------------------------------------------------


def _load_record(path: Path, manifest: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """A run's record, checked to be that run's: schema, suite and seed as the
    manifest says, so a copied or stale record cannot be averaged in."""
    record = _read_json(path)
    if not isinstance(record, dict) or not isinstance(record.get("metrics"), dict):
        raise BenchError(f"{path} is not a bench record")
    if record.get("schema") != SCHEMA:
        raise BenchError(f"{path} is record schema {record.get('schema')!r}, not {SCHEMA}")
    if record.get("suite") != manifest["suite"]:
        raise BenchError(f"{path} records suite {record.get('suite')!r}, not {manifest['suite']!r}")
    seed = record.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != run["seed"]:
        raise BenchError(f"{path} records seed {seed!r}, not the run's {run['seed']}")
    return record


def _record_identity(record: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint identity a record states: the sha256 its task verified
    and, for an ``hf://`` checkpoint, the model repo and commit it pinned.
    A record that states none is not a record bench wrote."""
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    sha256 = provenance.get("checkpoint_sha256")
    if not isinstance(sha256, str) or not sha256:
        raise BenchError(f"{run['dir']}: the record states no checkpoint sha256")
    identity: dict[str, Any] = {"sha256": sha256}
    model = provenance.get("model")
    if model is None:
        return identity
    if not isinstance(model, dict) or not model.get("repo") or not model.get("commit"):
        raise BenchError(f"{run['dir']}: the record states a model without a repo and commit")
    identity["model"] = {"repo": model["repo"], "commit": model["commit"]}
    if model.get("path"):
        identity["model"]["path"] = model["path"]
    return identity


def _metric_entry(pairs: list[tuple[int, float]]) -> dict[str, Any]:
    return {
        "mean": statistics.fmean([v for _, v in pairs]) if pairs else None,
        "sd": statistics.stdev([v for _, v in pairs]) if len(pairs) > 1 else None,
        "n": len(pairs),
        "values": [{"seed": seed, "value": value} for seed, value in pairs],
        "delta": None,
        "regression": None,
    }


def build_table(manifest_path: Path, baseline_path: Path | None = None) -> dict[str, Any]:
    """One row per suite/config: per metric, mean ± sample SD over the seeds
    that recorded, plus the runs that must not be averaged in and, per metric,
    the seeds whose record lacks it. The row's ``checkpoint`` names the
    checkpoint those records share — the identity that binds a table to the
    weights it measured, refused when the records do not agree on one."""
    manifest = _load_manifest(Path(manifest_path))
    entries: dict[int, list[dict[str, Any] | None]] = {
        seed: [] for seed in manifest["expected_seeds"]
    }
    identities: dict[int, dict[str, Any]] = {}
    for run in manifest["runs"]:
        path = Path(run["dir"]) / RECORD_NAME
        record = _load_record(path, manifest, run) if path.is_file() else None
        entries[run["seed"]].append(record)
        if record is not None:  # a duplicate seed is never averaged, nor asked
            identities[run["seed"]] = _record_identity(record, run)

    ok: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    duplicate: list[int] = []
    for seed, records in entries.items():
        found = [record for record in records if record is not None]
        if len(records) > 1:
            duplicate.append(seed)
        elif not found:
            missing.append(seed)
        else:
            ok[seed] = found[0]

    # one checkpoint behind the numbers: records that name two say this suite
    # ran on more than one, and no single table can stand for it
    checkpoint: dict[str, Any] | None = None
    for seed in sorted(ok):
        if checkpoint is None:
            checkpoint = identities[seed]
        elif identities[seed] != checkpoint:
            raise BenchError(
                f"the records name more than one checkpoint: seed {seed} recorded "
                f"{identities[seed]}, the others {checkpoint}"
            )

    metrics = sorted({name for record in ok.values() for name in record["metrics"]})
    non_finite: dict[str, list[int]] = {name: [] for name in metrics}
    gaps: dict[str, list[int]] = {name: [] for name in metrics}
    values: dict[str, list[tuple[int, float]]] = {name: [] for name in metrics}
    for seed in sorted(ok):
        for name in metrics:
            value = ok[seed]["metrics"].get(name)
            if value is None or isinstance(value, bool):
                gaps[name].append(seed)  # the record has no value for this metric
                continue
            if isinstance(value, int | float) and math.isfinite(value):
                values[name].append((seed, float(value)))
            else:
                non_finite[name].append(seed)

    row: dict[str, Any] = {
        "suite": manifest["suite"],
        "config": (manifest.get("spec") or {}).get("config"),
        # echoed so the JSON output — what a card quotes with --results — says
        # which weights the numbers are
        "checkpoint": checkpoint if checkpoint is not None else _unavailable("no run recorded"),
        "seeds": {
            "expected": sorted(entries),
            "recorded": sorted(ok),
            "missing": sorted(missing),
            "duplicate": sorted(duplicate),
        },
        "non_finite": non_finite,
        "metric_gaps": gaps,
        "metrics": {name: _metric_entry(pairs) for name, pairs in values.items()},
        # echoed so this output can serve as the next baseline
        "thresholds": {},
    }
    if baseline_path is not None:
        _apply_baseline(row, baseline_path)
    return row


def _apply_baseline(row: dict[str, Any], baseline_path: Path) -> None:
    baseline = _read_json(Path(baseline_path))
    base_metrics = baseline.get("metrics") if isinstance(baseline, dict) else None
    thresholds = baseline.get("thresholds") if isinstance(baseline, dict) else None
    base_metrics = {} if base_metrics is None else base_metrics
    thresholds = {} if thresholds is None else thresholds
    if not isinstance(base_metrics, dict) or not isinstance(thresholds, dict):
        raise BenchError(f"{baseline_path} is not a baseline (needs metrics and thresholds)")
    row["thresholds"] = thresholds
    checked = {name: _check_threshold(name, threshold) for name, threshold in thresholds.items()}
    for name, base in base_metrics.items():
        if not isinstance(base, dict):
            raise BenchError(f"{baseline_path}: the baseline metric {name} must be a mapping")
        mean = base.get("mean")
        if mean is not None and not _is_number(mean):
            raise BenchError(f"{baseline_path}: the baseline metric {name} needs a finite mean")
        # a metric the runs no longer emit stays visible, as an empty column,
        # with every recorded seed listed as its gap
        if name not in row["metrics"]:
            row["metrics"][name] = _metric_entry([])
            row["non_finite"][name] = []
            row["metric_gaps"][name] = list(row["seeds"]["recorded"])
    for name, entry in row["metrics"].items():
        base_mean = base_metrics[name].get("mean") if name in base_metrics else None
        if entry["mean"] is not None and base_mean is not None:
            entry["delta"] = round(entry["mean"] - float(base_mean), 12)  # drop float noise
        if name in checked and entry["delta"] is not None:
            allowed, higher = checked[name]
            entry["regression"] = _regression(entry["delta"], allowed, higher)


def _check_threshold(metric: str, threshold: Any) -> tuple[float, bool]:
    """A baseline threshold for ``metric``: how much worse than the baseline is
    still fine, and which direction is worse."""
    if not isinstance(threshold, dict) or "threshold" not in threshold:
        raise BenchError(f"the baseline threshold for {metric} needs a 'threshold'")
    allowed = threshold["threshold"]
    higher = threshold.get("higher_is_better")
    if not _is_number(allowed) or allowed < 0 or not isinstance(higher, bool):
        raise BenchError(
            f"the baseline threshold for {metric} needs a finite non-negative numeric "
            "'threshold' and a boolean 'higher_is_better'"
        )
    return float(allowed), higher


def _regression(delta: float, allowed: float, higher: bool) -> bool:
    """Worse than the baseline by more than ``allowed``; ``higher`` says which
    way is worse."""
    return delta < -allowed if higher else delta > allowed


def _metric_cell(entry: dict[str, Any]) -> str:
    if entry["n"] == 0:
        return "—"
    text = f"{entry['mean']:.3f}"
    if entry["sd"] is not None:
        text += f" ± {entry['sd']:.3f}"
    return f"{text} (n={entry['n']})"


def _delta_cell(entry: dict[str, Any]) -> str:
    if entry["delta"] is None:
        return ""
    text = f"{entry['delta']:+.3f}"
    if entry["regression"]:
        text += " (regression)"
    return text


def _joined(values: list[Any], none: str = "none") -> str:
    return ", ".join(str(value) for value in values) if values else none


def _metric_seeds_lines(per_metric: dict[str, list[int]]) -> str:
    """``metric: seeds 100, 101`` per metric that lists any seeds."""
    return "; ".join(
        f"{name}: seeds {', '.join(str(seed) for seed in seeds)}"
        for name, seeds in per_metric.items()
        if seeds
    )


def render_md(row: dict[str, Any]) -> str:
    metrics = row["metrics"]
    header = [
        cell
        for name in metrics
        for cell in (name, f"Δ {name}")  # each metric column pairs with its delta
    ]
    cells: list[str] = [str(row["suite"]), str(row["config"])]
    for entry in metrics.values():
        cells += [_metric_cell(entry), _delta_cell(entry)]
    lines = [
        "| " + " | ".join(["suite", "config", *header]) + " |",
        "|" + " --- |" * (len(header) + 2),
        "| " + " | ".join(cells) + " |",
    ]
    seeds = row["seeds"]
    lines += [
        f"- recorded {len(seeds['recorded'])} of {len(seeds['expected'])} seeds: "
        f"{_joined(seeds['recorded'])}",
        f"- missing (no record): {_joined(seeds['missing'])}",
        f"- duplicate (not averaged): {_joined(seeds['duplicate'])}",
        f"- non-finite (not averaged): {_metric_seeds_lines(row['non_finite']) or 'none'}",
        f"- metric gaps (not averaged): {_metric_seeds_lines(row['metric_gaps']) or 'none'}",
    ]
    return "\n".join(lines) + "\n"


def _csv_number(value: Any) -> Any:
    return "" if value is None else value


def render_csv(row: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    header = [
        "suite",
        "config",
        "seeds_expected",
        "seeds_recorded",
        "seeds_missing",
        "seeds_duplicate",
        "non_finite",
        "metric_gaps",
    ]
    for name in row["metrics"]:
        header += [f"{name} mean", f"{name} sd", f"{name} n", f"{name} delta", f"{name} regression"]
    seeds = row["seeds"]

    def by_metric(field: str) -> str:
        return "; ".join(
            f"{name}:{','.join(str(seed) for seed in metric_seeds)}"
            for name, metric_seeds in row[field].items()
            if metric_seeds
        )

    cells = [
        row["suite"],
        row["config"],
        " ".join(str(seed) for seed in seeds["expected"]),
        " ".join(str(seed) for seed in seeds["recorded"]),
        " ".join(str(seed) for seed in seeds["missing"]),
        " ".join(str(seed) for seed in seeds["duplicate"]),
        by_metric("non_finite"),
        by_metric("metric_gaps"),
    ]
    for entry in row["metrics"].values():
        cells += [
            _csv_number(entry["mean"]),
            _csv_number(entry["sd"]),
            entry["n"],
            _csv_number(entry["delta"]),
            "" if entry["regression"] is None else ("true" if entry["regression"] else "false"),
        ]
    writer.writerow(header)
    writer.writerow(cells)
    return buffer.getvalue()


def render_json(row: dict[str, Any]) -> str:
    return json.dumps(row, indent=2) + "\n"


# -- CLI ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa_agent.bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="verify a suite spec's pins and submit one array")
    p.add_argument("spec", type=Path, help="the suite spec YAML")
    p.add_argument("--bench-dir", type=Path, default=None, help="overrides $BENCH_DIR and $SCRATCH")
    p.add_argument("--dry-run", action="store_true", help="print the submission without making it")
    p.add_argument(
        "--max-parallel",
        type=int,
        metavar="N",
        default=None,
        help="cap the array's concurrency; no cap by default",
    )

    p = sub.add_parser("expand", help="write one suite spec per cell of a suite matrix")
    p.add_argument("matrix", type=Path, help="the suite matrix: a YAML file or a folder")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where the specs go; default <bench root>/specs/<matrix name>",
    )
    p.add_argument("--bench-dir", type=Path, default=None, help="overrides $BENCH_DIR and $SCRATCH")

    p = sub.add_parser("begin", help="verify a run's pins and stamp its execution provenance")
    p.add_argument("--run", type=Path, required=True, help="the run directory")

    p = sub.add_parser("end", help="stamp a run's end time, after its entry returned")
    p.add_argument("--run", type=Path, required=True, help="the run directory")

    p = sub.add_parser("record", help="write a run's record.json from what its task wrote")
    p.add_argument("--run", type=Path, required=True, help="the run directory")

    p = sub.add_parser("table", help="aggregate a manifest's records into a table")
    p.add_argument("manifest", type=Path)
    p.add_argument(
        "--baseline", type=Path, default=None, help="a table JSON output, plus thresholds"
    )
    p.add_argument("--format", choices=("md", "csv", "json"), default="md", help="output format")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "run":
            print(
                run_suite(
                    args.spec,
                    bench_dir=args.bench_dir,
                    dry_run=args.dry_run,
                    max_parallel=args.max_parallel,
                )
            )
        elif args.command == "expand":
            specs = _bench_root(args.bench_dir) / "specs"
            for path in expand_matrix(args.matrix, args.out, specs_root=specs):
                print(path)
        elif args.command == "begin":
            print(begin(args.run))
        elif args.command == "end":
            print(end(args.run))
        elif args.command == "record":
            print(write_record(args.run))
        else:
            row = build_table(args.manifest, args.baseline)
            rendered = {"md": render_md, "csv": render_csv, "json": render_json}[args.format](row)
            print(rendered, end="")  # the renderers end in a newline themselves
    except BenchError as err:
        print(f"bench: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

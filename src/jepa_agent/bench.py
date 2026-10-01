"""Planning benchmarks: suite specs, submitted runs, per-run records, tables.

A suite spec (YAML) pins everything a number depends on: the planning entry
point and config, the dataset, the task file and the checkpoint (both
sha256-verified before anything is submitted), and the evaluation seeds.
:func:`run_suite` turns one spec into one ``scripts/slurm/submit`` array, a
task per seed, each in its own run directory; every task ends in
``bench record``, which writes a versioned ``record.json`` from the run's
``final_eval/*`` metrics, its resolved config, and the provenance a
reproduction needs. A field that cannot be determined is recorded as
``{"unavailable": "<reason>"}``, never guessed. :func:`build_table` aggregates
one manifest's records — mean ± sample SD over the seeds that recorded, with
missing, duplicate and non-finite runs listed, never averaged — and against a
baseline JSON adds per-metric deltas and regression flags.

The CLI is ``python -m jepa_agent.bench`` (``bin/ja bench``); ``run`` and
``record`` work from the checkout root, like the Slurm launcher. This module
imports no torch, so it works from a core install.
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
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from jepa_agent.hub import sha256_file

log = logging.getLogger(__name__)

SCHEMA = 1  # record.json's schema version; bump on incompatible changes
RECORD_NAME = "record.json"
MANIFEST_NAME = "manifest.json"
#: written by the submitted task before its entry starts; record reads it for wall time
STARTED_MARKER = ".bench_started"
#: the Slurm options a spec's `sbatch:` list replaces; planning evals need one GPU
DEFAULT_SBATCH = ["--gres=gpu:1", "-t", "4:00:00"]
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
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
)


class BenchError(Exception):
    """A bench command cannot proceed; the message says why."""


def _unavailable(reason: str) -> dict[str, str]:
    return {"unavailable": reason}


@dataclass(frozen=True)
class SuiteSpec:
    """One benchmark suite, straight from its YAML (issue #76's spec)."""

    suite: str
    entry: str
    config: str
    overrides: list[str]
    data_path: str
    revision: str | None
    task_file: str
    task_sha256: str
    ckpt_path: str
    ckpt_sha256: str
    eval_seeds: list[int]
    sbatch: list[str] = field(default_factory=lambda: list(DEFAULT_SBATCH))


def load_spec(path: Path | str) -> SuiteSpec:
    """Read and validate a suite spec; every problem is a clear :class:`BenchError`."""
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
        key = re.sub(r"^(\+\+?|~)?", "", override)  # strip hydra's group prefixes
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
    if revision is not None and not isinstance(revision, str):
        raise bad("dataset.revision must be a string or null")

    tasks = sub("tasks", {"file": True, "sha256": True})
    task_file = tasks.get("file")
    if not isinstance(task_file, str) or not task_file.strip():
        raise bad("tasks.file must be a non-empty string")
    checkpoint = sub("checkpoint", {"path": True, "sha256": True})
    ckpt_path = checkpoint.get("path")
    if not isinstance(ckpt_path, str) or not ckpt_path.strip():
        raise bad("checkpoint.path must be a non-empty string")

    seeds = raw.get("eval_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise bad("eval_seeds must be a non-empty list of integers")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise bad("eval_seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise bad("eval_seeds repeats a seed")

    sbatch = raw.get("sbatch", None)
    if sbatch is None:
        sbatch = list(DEFAULT_SBATCH)
    elif not isinstance(sbatch, list) or not all(isinstance(o, str) for o in sbatch):
        raise bad(
            "sbatch must be a list of strings "
            "(quote times like '4:00:00': YAML reads those as numbers)"
        )

    return SuiteSpec(
        suite=suite,
        entry=entry,
        config=config,
        overrides=list(overrides),
        data_path=data_path,
        revision=revision,
        task_file=task_file,
        task_sha256=digest("tasks.sha256", tasks["sha256"]),
        ckpt_path=ckpt_path,
        ckpt_sha256=digest("checkpoint.sha256", checkpoint["sha256"]),
        eval_seeds=list(seeds),
        sbatch=list(sbatch),
    )


def _write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as JSON through a temp file, so a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _git(checkout: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _commit(checkout: Path) -> dict[str, Any]:
    """The checkout's commit. Best-effort: runs read the checkout at start time,
    not a snapshot of this commit (#76's open question)."""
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


def _image(checkout: Path) -> dict[str, Any]:
    """The pinned image reference, and the SIF the job actually ran (which
    ``SIF`` names, derived or custom)."""
    pinned: Any = _unavailable("no containers/IMAGE with exactly one reference")
    image_file = checkout / "containers" / "IMAGE"
    if image_file.is_file():
        lines = [
            line.strip()
            for line in image_file.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if len(lines) == 1:
            pinned = lines[0]
    sif = os.environ.get("SIF") or _unavailable("SIF is not set")
    return {"pinned": pinned, "sif": sif}


def _bench_root(bench_dir: Path | None) -> Path:
    if bench_dir is not None:
        return bench_dir
    if os.environ.get("BENCH_DIR"):
        return Path(os.environ["BENCH_DIR"])
    if os.environ.get("SCRATCH"):
        return Path(os.environ["SCRATCH"]) / "jepa-bench"
    raise BenchError("nowhere to put runs: set BENCH_DIR (or $SCRATCH) to a scratch path")


def _verify(what: str, path: Path, expected: str) -> None:
    if not path.is_file():
        raise BenchError(f"{what} does not exist: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise BenchError(f"{what} {path} fails its pin: sha256 {actual}, expected {expected}")


def task_command(spec: SuiteSpec, spec_path: Path, checkout: Path, seed: int, run_dir: Path) -> str:
    """The one line per array task: stamp the start, run the planning entry into
    the run's directory, then record it. Paths are quoted for the shell."""
    q = shlex.quote
    task = checkout / spec.task_file
    ckpt = checkout / spec.ckpt_path
    return " ".join(
        [
            f"date +%s > {q(str(run_dir / STARTED_MARKER))}",
            "&&",
            "python",
            q(spec.entry),
            q(f"--config-name={spec.config}"),
            *[q(override) for override in spec.overrides],
            q(f"ckpt_path={ckpt}"),
            "task_source=file",
            q(f"task_spec_path={task}"),
            q(f"dataset.data_path={spec.data_path}"),
            f"seed={seed}",
            q(f"hydra.run.dir={run_dir}"),
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "record",
            "--spec",
            q(str(spec_path)),
            "--run",
            q(str(run_dir)),
            f"--seed={seed}",
        ]
    )


def _job_ids(submit_stdout: str) -> list[str]:
    """The submitted array's job id: the last line matching ``<id>[;<cluster>]``,
    which is the one the real ``sbatch`` prints under ``--parsable`` (submit's
    own echoes all start with ``sbatch``, a number of commands, or the commands)."""
    ids = [
        match.group(1)
        for line in submit_stdout.splitlines()
        if (match := re.fullmatch(r"(\d+)(;\S*)?", line.strip()))
    ]
    return ids[-1:]


def run_suite(spec_path: Path, *, bench_dir: Path | None = None, dry_run: bool = False) -> Path:
    """Verify the spec's pins, then submit one array, a task per evaluation seed.

    Writes ``commands.txt`` and ``manifest.json`` under
    ``<bench root>/<suite>/<stamp>/`` and returns the manifest's path."""
    spec = load_spec(spec_path)
    spec_path = spec_path.resolve()
    checkout = Path.cwd()
    if not (checkout / "scripts" / "slurm" / "submit").is_file():
        raise BenchError(f"run from the checkout root: no scripts/slurm/submit under {checkout}")
    if not (checkout / spec.entry).is_file():
        raise BenchError(f"entry point does not exist: {checkout / spec.entry}")
    _verify("task file", checkout / spec.task_file, spec.task_sha256)
    _verify("checkpoint", checkout / spec.ckpt_path, spec.ckpt_sha256)

    root = _bench_root(bench_dir) / spec.suite
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_root = root / stamp
    suffix = 2
    while run_root.exists():  # a rerun in the same second gets its own root
        run_root = root / f"{stamp}-{suffix}"
        suffix += 1
    commands = run_root / "commands.txt"
    run_dirs = {seed: run_root / f"seed{seed}" for seed in spec.eval_seeds}
    for run_dir in run_dirs.values():
        run_dir.mkdir(parents=True)
    commands.write_text(
        "".join(
            task_command(spec, spec_path, checkout, seed, run_dir) + "\n"
            for seed, run_dir in run_dirs.items()
        )
    )

    submit = [
        "bash",
        "scripts/slurm/submit",
        *(["--dry-run"] if dry_run else []),
        "--commands",
        str(commands),
        "--output",
        f"{run_root}/slurm-%A_%a.out",
        "--parsable",
        *spec.sbatch,
    ]
    result = subprocess.run(submit, cwd=checkout, text=True, capture_output=True)
    if result.returncode != 0:
        raise BenchError(f"submit failed ({result.returncode}):\n{result.stderr}{result.stdout}")
    print(result.stdout, end="")

    if dry_run:
        job_ids: Any = _unavailable("dry run: nothing was submitted")
    else:
        job_ids = _job_ids(result.stdout)
        if not job_ids:
            raise BenchError(f"no job id in submit's output:\n{result.stdout}")
    manifest = {
        "suite": spec.suite,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "spec_path": str(spec_path),
        "spec_sha256": sha256_file(spec_path),
        "spec": asdict(spec),
        "expected_seeds": spec.eval_seeds,
        "runs": [{"seed": seed, "dir": str(dir_)} for seed, dir_ in run_dirs.items()],
        "job_ids": job_ids,
        "commit": _commit(checkout),
        "commands": str(commands),
    }
    path = run_root / MANIFEST_NAME
    _write_json(path, manifest)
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


def _resolved_config(run_dir: Path) -> Any:
    """The run's resolved config, as hydra saved it in ``.hydra/config.yaml``."""
    path = run_dir / ".hydra" / "config.yaml"
    if not path.is_file():
        return _unavailable(f"no resolved config at {path}")
    try:
        cfg = OmegaConf.load(path)
        try:
            return OmegaConf.to_container(cfg, resolve=True)
        except Exception:  # an interpolation that no longer resolves: keep it verbatim
            return OmegaConf.to_container(cfg, resolve=False)
    except Exception as err:
        return _unavailable(f"cannot read {path}: {err}")


def _wall_time(run_dir: Path) -> float | dict[str, str]:
    marker = run_dir / STARTED_MARKER
    if not marker.is_file():
        return _unavailable(f"no {STARTED_MARKER} in {run_dir}")
    try:
        return round(time.time() - float(marker.read_text().strip()), 3)
    except ValueError:
        return _unavailable(f"{marker} does not hold a start time")


def write_record(spec_path: Path, run_dir: Path, seed: int) -> Path:
    """Write ``<run_dir>/record.json``: the run's metrics, resolved config, and
    provenance. Runs from the checkout, after the planning entry returned."""
    spec = load_spec(spec_path)
    checkout = Path.cwd()
    config = _resolved_config(run_dir)
    if isinstance(config, dict):
        config_seed = config.get("seed")
        if (
            isinstance(config_seed, int)
            and not isinstance(config_seed, bool)
            and config_seed != seed
        ):
            raise BenchError(
                f"{run_dir} ran with seed {config_seed}, not {seed}: wrong run directory"
            )
    record = {
        "schema": SCHEMA,
        "suite": spec.suite,
        "seed": seed,
        "run_dir": str(run_dir),
        "metrics": _final_metrics(run_dir),
        "config": config,
        "provenance": {
            "commit": _commit(checkout),
            "uv_lock_sha256": _file_sha(checkout / "uv.lock"),
            "image": _image(checkout),
            "dataset_revision": spec.revision
            if spec.revision
            else _unavailable("not pinned in the spec"),
            "task_sha256": spec.task_sha256,
            "checkpoint_sha256": spec.ckpt_sha256,
            "eval_seed": seed,
            "wall_time_s": _wall_time(run_dir),
        },
    }
    path = run_dir / RECORD_NAME
    _write_json(path, record)
    return path


# -- table --------------------------------------------------------------------------


def build_table(manifest_path: Path, baseline_path: Path | None = None) -> dict[str, Any]:
    """One row per suite/config: per metric, mean ± sample SD over the seeds
    that recorded, plus the runs that must not be averaged in."""
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("runs"), list):
        raise BenchError(f"{manifest_path} is not a bench manifest")
    entries: dict[int, list[dict[str, Any] | None]] = {}
    for run in manifest["runs"]:
        path = Path(run["dir"]) / RECORD_NAME
        record = json.loads(path.read_text()) if path.is_file() else None
        entries.setdefault(int(run["seed"]), []).append(record)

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

    metrics = sorted({name for record in ok.values() for name in record.get("metrics", {})})
    non_finite: dict[str, list[int]] = {name: [] for name in metrics}
    values: dict[str, list[tuple[int, float]]] = {name: [] for name in metrics}
    for seed in sorted(ok):
        for name in metrics:
            value = ok[seed]["metrics"].get(name)
            if value is None or isinstance(value, bool):
                continue  # a record without this metric contributes to neither list
            if isinstance(value, int | float) and math.isfinite(value):
                values[name].append((seed, float(value)))
            else:
                non_finite[name].append(seed)

    row: dict[str, Any] = {
        "suite": manifest.get("suite"),
        "config": (manifest.get("spec") or {}).get("config"),
        "seeds": {
            "expected": sorted(entries),
            "recorded": sorted(ok),
            "missing": sorted(missing),
            "duplicate": sorted(duplicate),
        },
        "non_finite": non_finite,
        "metrics": {
            name: {
                "mean": statistics.fmean([v for _, v in pairs]) if pairs else None,
                "sd": statistics.stdev([v for _, v in pairs]) if len(pairs) > 1 else None,
                "n": len(pairs),
                "values": [{"seed": seed, "value": value} for seed, value in pairs],
                "delta": None,
                "regression": None,
            }
            for name, pairs in values.items()
        },
        # echoed so this output can serve as the next baseline
        "thresholds": {},
    }
    if baseline_path is not None:
        _apply_baseline(row, baseline_path)
    return row


def _apply_baseline(row: dict[str, Any], baseline_path: Path) -> None:
    baseline = json.loads(baseline_path.read_text())
    base_metrics = baseline.get("metrics") or {}
    thresholds = baseline.get("thresholds") or {}
    if not isinstance(base_metrics, dict) or not isinstance(thresholds, dict):
        raise BenchError(f"{baseline_path} is not a baseline (needs metrics and thresholds)")
    row["thresholds"] = thresholds
    for name, entry in row["metrics"].items():
        base = base_metrics.get(name) or {}
        base_mean = base.get("mean") if isinstance(base, dict) else None
        if entry["mean"] is not None and isinstance(base_mean, int | float):
            entry["delta"] = round(entry["mean"] - float(base_mean), 12)  # drop float noise
        threshold = thresholds.get(name)
        entry["regression"] = _regression(entry["delta"], threshold, name) if threshold else None


def _regression(delta: float | None, threshold: Any, metric: str) -> bool | None:
    """Worse than the baseline by more than ``threshold``; the direction comes
    from the baseline's ``higher_is_better``."""
    if delta is None:
        return None
    if not isinstance(threshold, dict) or "threshold" not in threshold:
        raise BenchError(f"the baseline threshold for {metric} needs 'threshold'")
    allowed = threshold["threshold"]
    higher = threshold.get("higher_is_better")
    if (
        isinstance(allowed, bool)
        or not isinstance(allowed, int | float)
        or not isinstance(higher, bool)
    ):
        raise BenchError(
            f"the baseline threshold for {metric} needs a numeric 'threshold' "
            "and a boolean 'higher_is_better'"
        )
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


def _non_finite_lines(row: dict[str, Any]) -> str:
    """``metric: seeds 100, 101`` per metric that has non-finite values."""
    return "; ".join(
        f"{name}: seeds {', '.join(str(seed) for seed in seeds)}"
        for name, seeds in row["non_finite"].items()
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
        f"- non-finite (not averaged): {_non_finite_lines(row) or 'none'}",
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
    ]
    for name in row["metrics"]:
        header += [f"{name} mean", f"{name} sd", f"{name} n", f"{name} delta", f"{name} regression"]
    seeds = row["seeds"]
    non_finite = "; ".join(
        f"{name}:{','.join(str(seed) for seed in seeds)}"
        for name, seeds in row["non_finite"].items()
        if seeds
    )
    cells = [
        row["suite"],
        row["config"],
        " ".join(str(seed) for seed in seeds["expected"]),
        " ".join(str(seed) for seed in seeds["recorded"]),
        " ".join(str(seed) for seed in seeds["missing"]),
        " ".join(str(seed) for seed in seeds["duplicate"]),
        non_finite,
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

    p = sub.add_parser("record", help="write a run's record.json after its entry returned")
    p.add_argument("--spec", type=Path, required=True, help="the suite spec the run came from")
    p.add_argument("--run", type=Path, required=True, help="the run directory")
    p.add_argument("--seed", type=int, required=True, help="the evaluation seed of this run")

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
            print(run_suite(args.spec, bench_dir=args.bench_dir, dry_run=args.dry_run))
        elif args.command == "record":
            print(write_record(args.spec, args.run, args.seed))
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

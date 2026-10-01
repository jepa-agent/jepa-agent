"""jepa_agent.bench: suite specs, submission, records, and tables.

The submission tests run the real ``scripts/slurm/submit`` against the fake
sbatch of the cluster fixture (tests/conftest.py); everything else runs the
module directly. No torch is needed anywhere.
"""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jepa_agent import bench
from jepa_agent.hub import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def spec_body(checkout: Path) -> dict:
    """A valid suite spec around real files in ``checkout``, digests included."""
    for rel, content in (
        ("projects/dummy/plan.py", "# a planning entry point\n"),
        ("tasks/task_spec.npz", b"tasks"),
        ("checkpoints/model.pt", b"weights"),
    ):
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return {
        "suite": "pointmaze",
        "entry": "projects/dummy/plan.py",
        "config": "plan_cem",
        "overrides": ["env=point_maze", "n_evals=50"],
        "dataset": {"data_path": "/data/point_maze", "revision": "v1"},
        "tasks": {
            "file": "tasks/task_spec.npz",
            "sha256": sha256_file(checkout / "tasks/task_spec.npz"),
        },
        "checkpoint": {
            "path": "checkpoints/model.pt",
            "sha256": sha256_file(checkout / "checkpoints/model.pt"),
        },
        "eval_seeds": [100, 101, 102],
        "sbatch": ["--gres=gpu:1", "-t", "4:00:00"],
    }


def dump_spec(checkout: Path, body: dict) -> Path:
    path = checkout / "spec.yaml"
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def write_spec(checkout: Path, **changes) -> Path:
    body = spec_body(checkout)
    body.update(changes)
    return dump_spec(checkout, body)


def run_cli(*args: str, cwd: Path, env=None, ok: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, "-m", "jepa_agent.bench", *args],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
    )
    if ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    return result


# -- the suite spec ----------------------------------------------------------------


def test_the_example_spec_loads():
    spec = bench.load_spec(ROOT / "benchmarks" / "v0.1" / "pointmaze-cem.yaml")
    assert spec.suite == "pointmaze-cem"
    assert spec.entry == "projects/temporal-straightening/plan.py"
    assert spec.config == "plan_cem"
    assert spec.revision is None
    assert spec.eval_seeds == [100, 101, 102]
    assert spec.sbatch == ["--gres=gpu:1", "-t", "4:00:00"]


@pytest.mark.parametrize(
    "field",
    ["suite", "entry", "config", "overrides", "dataset", "tasks", "checkpoint", "eval_seeds"],
)
def test_a_spec_needs_every_field(tmp_path, field):
    body = spec_body(tmp_path)
    del body[field]
    with pytest.raises(bench.BenchError, match=field):
        bench.load_spec(dump_spec(tmp_path, body))


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("suite", ""),
        ("suite", "a/b"),
        ("suite", ".hidden"),
        ("entry", 7),
        ("config", {}),
        ("overrides", "env=point_maze"),
        ("overrides", ["env=point_maze", 3]),
        ("dataset", "/data"),
        ("dataset", {"revision": "v1"}),  # data_path missing
        ("dataset", {"data_path": "/d", "revision": 3}),
        ("dataset", {"data_path": "/d", "tag": "v1"}),
        ("tasks", "tasks.npz"),
        ("tasks", {"file": "tasks.npz"}),  # sha256 missing
        ("tasks", {"file": "tasks.npz", "sha256": "not-a-digest"}),
        ("tasks", {"file": "tasks.npz", "sha256": 123456789012345678901234567890}),
        ("tasks", {"file": "", "sha256": "0" * 64}),
        ("checkpoint", {"path": "model.pt"}),  # sha256 missing
        ("checkpoint", {"path": "model.pt", "sha256": "abc"}),
        ("eval_seeds", []),
        ("eval_seeds", "100,101"),
        ("eval_seeds", [100, "101"]),
        ("eval_seeds", [100, True]),
        ("eval_seeds", [100, 100]),
        ("sbatch", "--gres=gpu:1"),
        ("sbatch", ["--gres=gpu:1", 4]),
    ],
)
def test_a_spec_rejects_malformed_fields(tmp_path, where, value):
    body = spec_body(tmp_path)
    body[where] = value
    with pytest.raises(bench.BenchError):
        bench.load_spec(dump_spec(tmp_path, body))


def test_a_spec_rejects_unknown_fields(tmp_path):
    body = spec_body(tmp_path)
    body["eval_seed"] = [100]  # a typo for eval_seeds
    with pytest.raises(bench.BenchError, match="eval_seed"):
        bench.load_spec(dump_spec(tmp_path, body))


def test_a_spec_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text("- suite\n- entry\n")
    with pytest.raises(bench.BenchError, match="mapping"):
        bench.load_spec(path)


def test_a_missing_spec_file_fails_clearly(tmp_path):
    with pytest.raises(bench.BenchError, match="cannot read"):
        bench.load_spec(tmp_path / "absent.yaml")


@pytest.mark.parametrize(
    "override",
    [
        "seed=5",
        "+seed=5",
        "ckpt_path=/x.pt",
        "task_source=dset",
        "task_spec_path=/x.npz",
        "dataset.data_path=/d",
        "hydra.run.dir=/x",
        "~seed",
    ],
)
def test_a_spec_cannot_override_what_bench_pins(tmp_path, override):
    body = spec_body(tmp_path)
    body["overrides"] = ["env=point_maze", override]
    with pytest.raises(bench.BenchError, match="bench pins from the spec"):
        bench.load_spec(dump_spec(tmp_path, body))


def test_a_spec_without_sbatch_takes_the_default(tmp_path):
    body = spec_body(tmp_path)
    del body["sbatch"]
    spec = bench.load_spec(dump_spec(tmp_path, body))
    assert spec.sbatch == bench.DEFAULT_SBATCH


# -- running a suite ----------------------------------------------------------------


def test_run_submits_one_array_and_writes_the_manifest(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    bench_dir = tmp_path / "bench"
    result = run_cli("run", str(spec), "--bench-dir", str(bench_dir), cwd=checkout, env=env)
    manifest_path = Path(result.stdout.strip().splitlines()[-1])
    assert manifest_path.name == "manifest.json"
    root = manifest_path.parent
    assert root.parent == bench_dir / "pointmaze"

    manifest = json.loads(manifest_path.read_text())
    assert manifest["suite"] == "pointmaze"
    assert manifest["spec_path"] == str(spec.resolve())
    assert manifest["spec_sha256"] == sha256_file(spec)
    assert manifest["spec"]["config"] == "plan_cem"
    assert manifest["expected_seeds"] == [100, 101, 102]
    assert [(run["seed"], run["dir"]) for run in manifest["runs"]] == [
        (seed, str(root / f"seed{seed}")) for seed in (100, 101, 102)
    ]
    assert manifest["job_ids"] == ["12345"]
    assert manifest["commit"] == {
        "sha": {"unavailable": "git rev-parse HEAD failed in the checkout"},
        "dirty": {"unavailable": "git status failed in the checkout"},
        "best_effort": True,
    }  # the fixture checkout is no git repo
    assert manifest["commands"] == str(root / "commands.txt")

    calls = [json.loads(line) for line in Path(env["SBATCH_LOG"]).read_text().splitlines()]
    assert calls == [
        [
            "--output",
            f"{root}/slurm-%A_%a.out",
            "--parsable",
            "--gres=gpu:1",
            "-t",
            "4:00:00",
            "--array=0-2%16",
            "scripts/slurm/run_array.sbatch",
        ]
    ]
    # submit copies the commands file into the bench root, next to the runs
    copied = next(p for p in root.glob("commands.*") if p.name != "commands.txt")
    assert copied.read_text() == (root / "commands.txt").read_text()


def test_run_commands_one_task_per_seed(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    result = run_cli("run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env)
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    lines = (root / "commands.txt").read_text().splitlines()
    assert len(lines) == 3
    parsed = [shlex.split(line) for line in lines]  # what bash -c will execute
    for seed, words in zip((100, 101, 102), parsed, strict=True):
        run_dir = root / f"seed{seed}"
        assert words == [
            "date",
            "+%s",
            ">",
            str(run_dir / bench.STARTED_MARKER),
            "&&",
            "python",
            "projects/dummy/plan.py",
            "--config-name=plan_cem",
            "env=point_maze",
            "n_evals=50",
            f"ckpt_path={checkout / 'checkpoints/model.pt'}",
            "task_source=file",
            f"task_spec_path={checkout / 'tasks/task_spec.npz'}",
            "dataset.data_path=/data/point_maze",
            f"seed={seed}",
            f"hydra.run.dir={run_dir}",
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "record",
            "--spec",
            str(spec.resolve()),
            "--run",
            str(run_dir),
            f"--seed={seed}",
        ]
        assert run_dir.is_dir()


def test_run_quotes_paths_with_spaces(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    bench_dir = tmp_path / "bench dir"
    result = run_cli("run", str(spec), "--bench-dir", str(bench_dir), cwd=checkout, env=env)
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    line = (root / "commands.txt").read_text().splitlines()[0]
    # shlex.split must reconstruct one argument per token, not split on the space
    assert str(root / "seed100" / bench.STARTED_MARKER) in shlex.split(line)


def test_run_refuses_a_digest_mismatch_before_submitting(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    (checkout / "tasks/task_spec.npz").write_bytes(b"tampered")
    bench_dir = tmp_path / "bench"
    result = run_cli(
        "run", str(spec), "--bench-dir", str(bench_dir), cwd=checkout, env=env, ok=False
    )
    assert "fails its pin" in result.stderr
    assert "task file" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()  # nothing was submitted
    assert not bench_dir.exists()  # and nothing was created


def test_run_refuses_a_missing_pinned_file_before_submitting(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    (checkout / "checkpoints/model.pt").unlink()
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env, ok=False
    )
    assert "does not exist" in result.stderr and "checkpoint" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()


def test_run_refuses_a_missing_entry_point(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    (checkout / "projects/dummy/plan.py").unlink()
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env, ok=False
    )
    assert "entry point does not exist" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()


def test_run_needs_the_checkout_or_a_bench_dir(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    result = run_cli("run", str(spec), cwd=elsewhere, env=env, ok=False)
    assert "run from the checkout root" in result.stderr

    env_without = dict(env)
    env_without.pop("BENCH_DIR", None)
    env_without.pop("SCRATCH", None)
    result = run_cli("run", str(spec), cwd=checkout, env=env_without, ok=False)
    assert "nowhere to put runs" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()

    env_scratch = dict(env_without)
    env_scratch["SCRATCH"] = str(tmp_path / "scratch")
    run_cli("run", str(spec), cwd=checkout, env=env_scratch)
    assert (tmp_path / "scratch/jepa-bench/pointmaze").is_dir()


def test_run_dry_run_submits_nothing_but_writes_everything_else(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    bench_dir = tmp_path / "bench"
    result = run_cli(
        "run", str(spec), "--bench-dir", str(bench_dir), "--dry-run", cwd=checkout, env=env
    )
    assert not Path(env["SBATCH_LOG"]).exists()
    assert "sbatch" in result.stdout  # submit echoes the submission it did not make
    manifest_path = Path(result.stdout.strip().splitlines()[-1])
    manifest = json.loads(manifest_path.read_text())
    assert manifest["job_ids"]["unavailable"] == "dry run: nothing was submitted"
    assert manifest["expected_seeds"] == [100, 101, 102]
    assert (manifest_path.parent / "commands.txt").is_file()


def test_run_defaults_sbatch_options_when_the_spec_has_none(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout, sbatch=None)
    run_cli("run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env)
    calls = [json.loads(line) for line in Path(env["SBATCH_LOG"]).read_text().splitlines()]
    assert calls[0][2:] == [
        "--parsable",
        *bench.DEFAULT_SBATCH,
        "--array=0-2%16",
        "scripts/slurm/run_array.sbatch",
    ]


def test_run_records_the_commit_and_the_dirty_tree(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    git = ["git", "-C", str(checkout)]
    identity = ["-c", "user.email=b@bench", "-c", "user.name=bench"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, *identity, "add", "-A"], check=True)
    subprocess.run([*git, *identity, "commit", "-q", "-m", "bench"], check=True)
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, text=True, capture_output=True
    ).stdout.strip()

    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    manifest = json.loads(Path(result.stdout.strip().splitlines()[-1]).read_text())
    assert manifest["commit"]["sha"] == sha
    assert manifest["commit"]["dirty"] is False

    (checkout / "uncommitted.txt").write_text("dirty\n")
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    manifest = json.loads(Path(result.stdout.strip().splitlines()[-1]).read_text())
    assert manifest["commit"]["sha"] == sha
    assert manifest["commit"]["dirty"] is True


# -- recording a run ----------------------------------------------------------------


def a_checkout(tmp_path: Path, *, with_provenance_files: bool = True) -> Path:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    if with_provenance_files:
        (checkout / "uv.lock").write_text("lock\n")
        (checkout / "containers").mkdir()
        (checkout / "containers/IMAGE").write_text(
            "registry.example/team/base@sha256:" + "a" * 64 + "\n"
        )
    return checkout


def a_run(
    run_dir: Path, *, seed: int = 100, final: dict | None = None, started: float | None = None
):
    (run_dir / ".hydra").mkdir(parents=True)
    (run_dir / ".hydra/config.yaml").write_text(f"seed: {seed}\ngoal_H: 25\n")
    entries = [{"step": 1, "mpc/success_rate": 0.1}]
    if final is not None:
        entries.append({f"final_eval/{name}": value for name, value in final.items()})
    (run_dir / "logs.json").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    if started is not None:
        (run_dir / bench.STARTED_MARKER).write_text(str(started))
    return run_dir


def record_env(**extra: str) -> dict:
    env = {name: value for name, value in os.environ.items() if name != "SIF"}
    env.update(extra)
    return env


def test_record_writes_the_full_record(tmp_path):
    checkout = a_checkout(tmp_path)
    spec = write_spec(checkout)
    git = ["git", "-C", str(checkout)]
    identity = ["-c", "user.email=b@bench", "-c", "user.name=bench"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, *identity, "add", "-A"], check=True)
    subprocess.run([*git, *identity, "commit", "-q", "-m", "bench"], check=True)
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, text=True, capture_output=True
    ).stdout.strip()
    run_dir = a_run(
        tmp_path / "root/seed100",
        seed=100,
        final={"success_rate": 0.42, "mean_dist": 0.5},
        started=time.time() - 60,
    )
    result = run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(SIF="/scratch/image.sif"),
    )
    assert result.stdout.strip() == str(run_dir / "record.json")

    record = json.loads((run_dir / "record.json").read_text())
    assert record["schema"] == 1
    assert record["suite"] == "pointmaze"
    assert record["seed"] == 100
    assert record["run_dir"] == str(run_dir)
    assert record["metrics"] == {
        "final_eval/success_rate": 0.42,
        "final_eval/mean_dist": 0.5,
    }
    assert record["config"] == {"seed": 100, "goal_H": 25}
    provenance = record["provenance"]
    assert provenance["task_sha256"] == sha256_file(checkout / "tasks/task_spec.npz")
    assert provenance["checkpoint_sha256"] == sha256_file(checkout / "checkpoints/model.pt")
    assert provenance["dataset_revision"] == "v1"
    assert provenance["eval_seed"] == 100
    assert 59 <= provenance["wall_time_s"] <= 61
    assert provenance["uv_lock_sha256"] == sha256_file(checkout / "uv.lock")
    assert provenance["image"] == {
        "pinned": "registry.example/team/base@sha256:" + "a" * 64,
        "sif": "/scratch/image.sif",
    }
    assert provenance["commit"] == {"sha": sha, "dirty": False, "best_effort": True}
    assert not list(run_dir.glob("record.json.tmp"))  # the temp file is gone


def test_record_marks_undeterminable_fields_unavailable(tmp_path):
    checkout = a_checkout(tmp_path, with_provenance_files=False)
    body = spec_body(checkout)
    body["dataset"]["revision"] = None  # local data, no pinned revision
    spec = dump_spec(checkout, body)
    run_dir = a_run(tmp_path / "root/seed100", seed=100, final={"success_rate": 0.42})
    run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(),
    )
    provenance = json.loads((run_dir / "record.json").read_text())["provenance"]
    assert provenance["wall_time_s"]["unavailable"] == f"no {bench.STARTED_MARKER} in {run_dir}"
    assert provenance["uv_lock_sha256"]["unavailable"] == f"no {checkout / 'uv.lock'}"
    assert provenance["image"]["pinned"]["unavailable"]
    assert provenance["image"]["sif"]["unavailable"] == "SIF is not set"
    assert provenance["dataset_revision"]["unavailable"] == "not pinned in the spec"
    assert provenance["commit"]["sha"]["unavailable"]
    assert provenance["commit"]["dirty"]["unavailable"]  # no git repo here
    assert provenance["commit"]["best_effort"] is True  # the marker stays either way


def test_record_refuses_a_run_without_final_metrics(tmp_path):
    checkout = a_checkout(tmp_path)
    spec = write_spec(checkout)
    run_dir = a_run(tmp_path / "root/seed100", final=None)
    result = run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(),
        ok=False,
    )
    assert "no final_eval" in result.stderr
    assert not (run_dir / "record.json").exists()

    (run_dir / "logs.json").write_text("not json\n")
    result = run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(),
        ok=False,
    )
    assert "malformed line" in result.stderr

    (run_dir / "logs.json").unlink()
    result = run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(),
        ok=False,
    )
    assert "did not run" in result.stderr


def test_record_refuses_a_run_directory_whose_seed_differs(tmp_path):
    checkout = a_checkout(tmp_path)
    spec = write_spec(checkout)
    run_dir = a_run(tmp_path / "root/seed100", seed=101, final={"success_rate": 0.42})
    result = run_cli(
        "record",
        "--spec",
        str(spec),
        "--run",
        str(run_dir),
        "--seed",
        "100",
        cwd=checkout,
        env=record_env(),
        ok=False,
    )
    assert "seed 101, not 100" in result.stderr
    assert not (run_dir / "record.json").exists()


# -- the table ----------------------------------------------------------------------


def write_manifest(root: Path, seeds: list[int], *, runs: list[dict] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "suite": "pointmaze",
        "spec": {"config": "plan_cem"},
        "expected_seeds": seeds,
        "runs": runs
        if runs is not None
        else [{"seed": s, "dir": str(root / f"seed{s}")} for s in seeds],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest) + "\n")
    return path


def write_record(run_dir: Path, metrics: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "record.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "suite": "pointmaze",
                "metrics": {f"final_eval/{name}": value for name, value in metrics.items()},
            }
        )
        + "\n"
    )
    return path


def test_table_means_and_sample_sd(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101, 102])
    for seed, value in zip((100, 101, 102), (0.4, 0.5, 0.6), strict=True):
        write_record(root / f"seed{seed}", {"success_rate": value})
    row = bench.build_table(manifest)
    assert row["suite"] == "pointmaze"
    assert row["config"] == "plan_cem"
    assert row["seeds"] == {
        "expected": [100, 101, 102],
        "recorded": [100, 101, 102],
        "missing": [],
        "duplicate": [],
    }
    assert row["non_finite"] == {"final_eval/success_rate": []}
    entry = row["metrics"]["final_eval/success_rate"]
    assert entry["mean"] == pytest.approx(0.5)
    assert entry["sd"] == pytest.approx(0.1)  # the sample SD, not the population one
    assert entry["n"] == 3
    assert entry["values"] == [
        {"seed": 100, "value": 0.4},
        {"seed": 101, "value": 0.5},
        {"seed": 102, "value": 0.6},
    ]


def test_a_single_seed_has_no_sample_sd(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4})
    entry = bench.build_table(manifest)["metrics"]["final_eval/success_rate"]
    assert entry == {
        "mean": 0.4,
        "sd": None,
        "n": 1,
        "values": [{"seed": 100, "value": 0.4}],
        "delta": None,
        "regression": None,
    }


def test_table_reports_missing_duplicate_and_non_finite_runs_without_averaging(tmp_path):
    root = tmp_path / "root"
    runs = [
        {"seed": 100, "dir": str(root / "seed100")},
        {"seed": 101, "dir": str(root / "seed101")},  # no record: missing
        {"seed": 102, "dir": str(root / "seed102")},
        {"seed": 103, "dir": str(root / "seed103")},  # listed twice: duplicate
        {"seed": 103, "dir": str(root / "seed103")},
        {"seed": 104, "dir": str(root / "seed104")},
    ]
    manifest = write_manifest(root, [100, 101, 102, 103, 104], runs=runs)
    write_record(root / "seed100", {"success_rate": 0.4})
    write_record(root / "seed102", {"success_rate": float("nan")})  # non-finite
    write_record(root / "seed103", {"success_rate": 0.99})  # never averaged: a duplicate
    write_record(root / "seed104", {"success_rate": 0.6})
    row = bench.build_table(manifest)
    # 102 recorded a run, just not a finite value for this metric
    assert row["seeds"]["recorded"] == [100, 102, 104]
    assert row["seeds"]["missing"] == [101]
    assert row["seeds"]["duplicate"] == [103]
    assert row["non_finite"] == {"final_eval/success_rate": [102]}
    entry = row["metrics"]["final_eval/success_rate"]
    assert entry["mean"] == pytest.approx(0.5) and entry["n"] == 2


def test_table_baseline_deltas_and_regressions(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    write_record(root / "seed100", {"success_rate": 0.4, "mean_dist": 0.9})
    write_record(root / "seed101", {"success_rate": 0.6, "mean_dist": 1.1})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {
                    "final_eval/success_rate": {"mean": 0.7},
                    "final_eval/mean_dist": {"mean": 0.85},
                },
                "thresholds": {
                    "final_eval/success_rate": {"threshold": 0.05, "higher_is_better": True},
                    "final_eval/mean_dist": {"threshold": 0.2, "higher_is_better": False},
                },
            }
        )
        + "\n"
    )
    row = bench.build_table(manifest, baseline)
    success = row["metrics"]["final_eval/success_rate"]
    assert success["mean"] == pytest.approx(0.5)
    assert success["delta"] == pytest.approx(-0.2)
    assert success["regression"] is True  # 0.2 below the baseline, past 0.05
    dist = row["metrics"]["final_eval/mean_dist"]
    assert dist["mean"] == pytest.approx(1.0)
    assert dist["delta"] == pytest.approx(0.15)
    assert dist["regression"] is False  # 0.15 above the baseline, inside 0.2
    assert row["thresholds"] == json.loads(baseline.read_text())["thresholds"]


def test_table_without_a_threshold_has_no_regression_verdict(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": {"final_eval/success_rate": {"mean": 0.9}}}) + "\n")
    row = bench.build_table(manifest, baseline)
    entry = row["metrics"]["final_eval/success_rate"]
    assert entry["delta"] == pytest.approx(-0.5)
    assert entry["regression"] is None  # the baseline set no threshold


@pytest.mark.parametrize(
    "threshold",
    [
        {"higher_is_better": True},
        {"threshold": 0.1, "higher_is_better": "yes"},
        {"threshold": "0.1", "higher_is_better": True},
        {"threshold": True, "higher_is_better": True},
    ],
)
def test_table_refuses_a_malformed_baseline_threshold(tmp_path, threshold):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {"final_eval/success_rate": {"mean": 0.9}},
                "thresholds": {"final_eval/success_rate": threshold},
            }
        )
        + "\n"
    )
    with pytest.raises(bench.BenchError, match="threshold"):
        bench.build_table(manifest, baseline)


def test_table_refuses_something_that_is_not_a_baseline(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": 4}) + "\n")
    with pytest.raises(bench.BenchError, match="not a baseline"):
        bench.build_table(manifest, baseline)
    with pytest.raises(bench.BenchError, match="not a bench manifest"):
        bench.build_table(baseline)


def test_table_formats_md_csv_and_json(tmp_path):
    root = tmp_path / "root"
    runs = [
        {"seed": 100, "dir": str(root / "seed100")},
        {"seed": 101, "dir": str(root / "seed101")},  # missing
    ]
    manifest = write_manifest(root, [100, 101], runs=runs)
    write_record(root / "seed100", {"success_rate": 0.42})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {"final_eval/success_rate": {"mean": 0.5}},
                "thresholds": {
                    "final_eval/success_rate": {"threshold": 0.05, "higher_is_better": True}
                },
            }
        )
        + "\n"
    )

    md = run_cli("table", str(manifest), "--baseline", str(baseline), cwd=tmp_path).stdout
    assert md.splitlines()[:3] == [
        "| suite | config | final_eval/success_rate | Δ final_eval/success_rate |",
        "| --- | --- | --- | --- |",
        "| pointmaze | plan_cem | 0.420 (n=1) | -0.080 (regression) |",
    ]
    assert "- missing (no record): 101" in md
    assert "- recorded 1 of 2 seeds: 100" in md

    csv_table = run_cli(
        "table", str(manifest), "--baseline", str(baseline), "--format", "csv", cwd=tmp_path
    ).stdout
    assert csv_table.splitlines() == [
        "suite,config,seeds_expected,seeds_recorded,seeds_missing,seeds_duplicate,non_finite,"
        "final_eval/success_rate mean,final_eval/success_rate sd,final_eval/success_rate n,"
        "final_eval/success_rate delta,final_eval/success_rate regression",
        "pointmaze,plan_cem,100 101,100,101,,,0.42,,1,-0.08,true",
    ]

    as_json = run_cli(
        "table", str(manifest), "--baseline", str(baseline), "--format", "json", cwd=tmp_path
    ).stdout
    row = json.loads(as_json)
    assert row["metrics"]["final_eval/success_rate"]["delta"] == pytest.approx(-0.08)
    assert row["thresholds"]["final_eval/success_rate"]["higher_is_better"] is True
    # a table's own output is a baseline: comparing against itself gives no delta
    same = tmp_path / "same.json"
    same.write_text(as_json)
    row = bench.build_table(manifest, same)
    assert row["metrics"]["final_eval/success_rate"]["delta"] == pytest.approx(0.0)
    assert row["metrics"]["final_eval/success_rate"]["regression"] is False


def test_table_marks_non_finite_cells(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    write_record(root / "seed100", {"success_rate": float("nan")})
    write_record(root / "seed101", {"success_rate": float("inf")})
    md = run_cli("table", str(manifest), cwd=tmp_path).stdout
    assert "| pointmaze | plan_cem | — |  |" in md  # empty cell: no baseline
    assert "- non-finite (not averaged): final_eval/success_rate: seeds 100, 101" in md

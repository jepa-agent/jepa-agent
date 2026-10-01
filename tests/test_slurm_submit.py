"""Exercise the CLI with fake Slurm; no host uv/Apptainer or cluster required."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARGS = ["--all-extras", "--no-extra", "envs-rope"]


def _storage_vars():
    """Return the launcher storage list from scripts/slurm/common.sh."""
    text = (ROOT / "scripts/slurm/common.sh").read_text()
    start = text.index("STORAGE_VARS=(") + len("STORAGE_VARS=(")
    end = text.index(")", start)
    return text[start:end].split()


def stamp(checkout, args=DEFAULT_ARGS):
    data = b"".join(
        hashlib.sha256((checkout / name).read_bytes()).hexdigest().encode() + b"  -\n"
        for name in ("uv.lock", "pyproject.toml", ".python-version")
        if (checkout / name).exists()
    )
    data += b"".join(arg.encode() + b"\0" for arg in ["--frozen", *args])
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def cluster(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copytree(ROOT / "scripts/slurm", checkout / "scripts/slurm")
    (checkout / "containers").mkdir()
    shutil.copy(ROOT / "containers/IMAGE", checkout / "containers/IMAGE")
    (checkout / "uv.lock").write_text("lock\n")
    (checkout / "pyproject.toml").write_text("project\n")
    (checkout / ".venv/bin").mkdir(parents=True)
    python = checkout / ".venv/bin/python"
    python.write_text("#!/bin/bash\nexit 0\n")
    python.chmod(0o755)
    (checkout / ".venv/.jepa-sync-stamp").write_text(stamp(checkout) + "\n")
    env = os.environ.copy()
    for name in list(env):
        if (
            name.startswith(("JEPA_", "APPTAINER", "SLURM_"))
            or name == "SIF"
            or name in _storage_vars()
            or name in ("UV_PYTHON_INSTALL_DIR", "SBATCH_ACCOUNT", "SBATCH_PARTITION")
        ):
            env.pop(name)
    env["HOME"] = str(tmp_path / "home")
    for name in (
        "SIF_DIR",
        "APPTAINER_HOME",
        "APPTAINER_CACHEDIR",
        "APPTAINER_CONFIGDIR",
        "UV_PYTHON_INSTALL_DIR",
    ):
        env[name] = str(tmp_path / name.lower())
        Path(env[name]).mkdir()
    digest = (checkout / "containers/IMAGE").read_text().strip().split(":")[-1]
    image = Path(env["SIF_DIR"]) / f"jepa-agent-base@sha256-{digest}.sif"
    image.touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if shutil.which("flock") is None:
        # macOS has no flock; scheduler/runtime tests only verify its invocation.
        lock = bin_dir / "flock"
        lock.write_text("#!/bin/bash\nexit 0\n")
        lock.chmod(0o755)
    fake = bin_dir / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, sys\n"
        "with open(os.environ['SBATCH_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "with open(os.environ['SBATCH_LOG'] + '.partition', 'a') as f:\n"
        "    f.write(os.environ.get('SBATCH_PARTITION', '-') + '\\n')\n"
        "print('12345;cluster')\n"
    )
    fake.chmod(0o755)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["SBATCH_LOG"] = str(tmp_path / "sbatch.jsonl")
    return checkout, env, image


def submit(cluster, *args, ok=True):
    checkout, env, _ = cluster
    result = subprocess.run(
        ["bash", "scripts/slurm/submit", *args],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    if ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
    log = Path(env["SBATCH_LOG"])
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls


@pytest.mark.parametrize(
    "stale", [None, "venv", "image", "lock", "args", "python-version", "interpreter"]
)
@pytest.mark.parametrize("dry", [False, True])
def test_prep_and_dry_run(cluster, stale, dry):
    checkout, env, image = cluster
    if stale == "venv":
        (checkout / ".venv/.jepa-sync-stamp").unlink()
    elif stale == "image":
        image.unlink()
    elif stale == "lock":
        (checkout / "uv.lock").write_text("changed\n")
    elif stale == "python-version":
        (checkout / ".python-version").write_text("3.12\n")
    elif stale == "interpreter":
        (checkout / ".venv/bin/python").chmod(0o644)
    elif stale == "args":
        env["JEPA_SYNC_ARGS"] = "--extra train"
    env["JEPA_PREP_SBATCH_ARGS"] = "--account=lab --partition=cpu --time=00:45:00"
    result, calls = submit(cluster, *(["--dry-run"] if dry else []), "--", "python", "train.py")
    if dry:
        assert not calls
        assert sum(line.startswith("sbatch ") for line in result.stdout.splitlines()) == (
            2 if stale else 1
        )
        assert ("--dependency=afterok:PREP_JOB_ID" in result.stdout) == bool(stale)
    else:
        assert len(calls) == (2 if stale else 1)
        if stale:
            assert calls[0][-1] == "scripts/slurm/prep.sbatch"
            assert "--partition=cpu" in calls[0]
            assert "--dependency=afterok:12345" in calls[-1]
        assert calls[-1][-3:] == ["scripts/slurm/run.sbatch", "python", "train.py"]


def test_passthrough_and_override(cluster):
    checkout, env, image = cluster
    env["SIF"] = str(image.parent / "custom.sif")
    Path(env["SIF"]).touch()
    image.unlink()
    options = ["-A", "lab", "--gres=gpu:1", "-J", "name with space", "-o", "logs/custom.out"]
    _, calls = submit(cluster, *options, "--", "python", "train.py", "value=a b", "--dry-run")
    assert calls == [
        [*options, "scripts/slurm/run.sbatch", "python", "train.py", "value=a b", "--dry-run"]
    ]
    assert (checkout / "logs").is_dir()


@pytest.mark.parametrize("dry", [False, True])
def test_sweep(cluster, dry):
    checkout, _, _ = cluster
    result, calls = submit(
        cluster,
        *(["--dry-run"] if dry else []),
        "--sweep",
        "--max-parallel",
        "3",
        "--",
        "python",
        "train.py",
        "a=1,2",
        "+b=x,y",
        "++layers=[a,b]",
        'label="hello, world"',
        r"escaped=a\,b",
        "q='it is, quoted'",
        "dict={x:1,y:2}",
    )
    commands = next((checkout / "outputs/slurm").glob("commands.*")).read_text().splitlines()
    parsed = [shlex.split(line) for line in commands]
    assert [(p[2], p[3]) for p in parsed] == [
        ("a=1", "+b=x"),
        ("a=1", "+b=y"),
        ("a=2", "+b=x"),
        ("a=2", "+b=y"),
    ]
    assert all(
        p[4:]
        == [
            "++layers=[a,b]",
            'label="hello, world"',
            r"escaped=a\,b",
            "q='it is, quoted'",
            "dict={x:1,y:2}",
        ]
        for p in parsed
    )
    assert "4 commands" in result.stdout
    if dry:
        assert not calls
    else:
        assert "--array=0-3%3" in calls[0]
        assert "--output=outputs/slurm/%x-%A_%a.out" in calls[0]


def test_commands(cluster):
    checkout, _, _ = cluster
    commands = checkout / "input.txt"
    commands.write_text("\n# comment\n   # another\npython one.py\n\npython two.py 'x y'")
    _, calls = submit(cluster, "--commands", str(commands))
    copied = next((checkout / "outputs/slurm").glob("commands.*"))
    assert copied.read_text() == "python one.py\npython two.py 'x y'\n"
    assert "--array=0-1%16" in calls[0]


@pytest.mark.parametrize(
    "location",
    [
        "checkout",
        "APPTAINER_HOME",
        "SIF_DIR",
        "HF_HOME",
        "CACHE_ROOT",
        "MAMBA_ROOT_PREFIX",
        "symlink",
    ],
)
def test_home_refusal(cluster, location):
    checkout, env, _ = cluster
    if location == "checkout":
        env["HOME"] = str(checkout.parent)
    elif location == "symlink":
        Path(env["HOME"]).mkdir()
        link = checkout.parent / "alias"
        link.symlink_to(env["HOME"], target_is_directory=True)
        env["SIF_DIR"] = str(link / "images")
    else:
        env[location] = env["HOME"] + "/bad"
    result, calls = submit(cluster, "--dry-run", "--", "true", ok=False)
    assert "$HOME" in result.stderr
    assert not calls


def test_missing_environment(cluster):
    _, env, _ = cluster
    del env["APPTAINER_CONFIGDIR"]
    result, calls = submit(cluster, "--", "true", ok=False)
    assert "source env.sh" in result.stderr
    assert not calls


@pytest.mark.parametrize("gpu", [False, True])
def test_run_environment_and_changed_stamp(cluster, gpu):
    checkout, env, image = cluster
    fake = Path(env["SBATCH_LOG"]).parent / "bin/apptainer"
    fake.write_text(
        "#!/bin/bash\n"
        'printf \'%s\\n\' "$APPTAINERENV_PREPEND_PATH" "$APPTAINERENV_VIRTUAL_ENV" "$@"\n'
    )
    fake.chmod(0o755)
    env.update(
        SIF=str(image),
        SLURM_SUBMIT_DIR=str(checkout),
        SLURM_JOB_ID="12345",
        JEPA_EXPECTED_STAMP=stamp(checkout),
    )
    if gpu:
        env["SLURM_GPUS_ON_NODE"] = "1"
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(
        ["bash", "scripts/slurm/run.sbatch", "python", "train.py"],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert ("--nv" in result.stdout) == gpu
    assert str(checkout / ".venv/bin") in result.stdout
    (checkout / "uv.lock").write_text("edited after submission")
    result = subprocess.run(
        ["bash", "scripts/slurm/run.sbatch", "true"],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "venv stamp changed or missing" in result.stderr


@pytest.mark.parametrize("failure", [None, "pull", "uv", "sync"])
def test_prep_container_only_and_cleanup(cluster, failure):
    checkout, env, image = cluster
    image.unlink()
    (checkout / ".venv/.jepa-sync-stamp").unlink()
    env.update(
        SIF=str(image),
        SLURM_SUBMIT_DIR=str(checkout),
        SLURM_JOB_ID="12345",
        JEPA_EXPECTED_STAMP=stamp(checkout),
        JEPA_IMAGE=(checkout / "containers/IMAGE").read_text().strip().splitlines()[-1],
        PREP_LOG=str(checkout / "prep.jsonl"),
        FAIL_STAGE=failure or "",
    )
    fake = Path(env["SBATCH_LOG"]).parent / "bin/apptainer"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['PREP_LOG'], 'a') as f:\n"
        "    f.write(json.dumps([args, os.environ['APPTAINER_TMPDIR']]) + '\\n')\n"
        "if args[0] == 'pull':\n"
        "    pathlib.Path(args[1]).write_text('fake image')\n"
        "    if os.environ['FAIL_STAGE'] == 'pull': sys.exit(1)\n"
        "if '--version' in args and os.environ['FAIL_STAGE'] == 'uv': sys.exit(1)\n"
        "if 'sync' in args and os.environ['FAIL_STAGE'] == 'sync': sys.exit(1)\n"
    )
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", "scripts/slurm/prep.sbatch"],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    assert (result.returncode == 0) == (failure is None), result.stderr
    calls = [json.loads(line) for line in Path(env["PREP_LOG"]).read_text().splitlines()]
    assert calls[0][0][0] == "pull"
    assert calls[0][0][1].endswith(".partial")
    assert calls[0][0][2] == f"docker://{env['JEPA_IMAGE']}"
    for _, tmp in calls:
        assert tmp.startswith("/tmp/jepa")
        assert not Path(tmp).exists()
    assert not list(image.parent.glob("*.partial"))
    assert (checkout / ".venv/.jepa-sync-stamp").exists() == (failure is None)
    if failure is None:
        assert image.exists()
        assert (
            Path(f"{image}.sha256")
            .read_text()
            .startswith(hashlib.sha256(b"fake image").hexdigest())
        )
        assert any("--allow-existing" in args for args, _ in calls)
        sync = next(args for args, _ in calls if "sync" in args)
        assert sync[-5:] == ["sync", "--frozen", *DEFAULT_ARGS]
    if failure == "uv":
        assert "no host fallback" in result.stderr


def test_existing_dependency_is_preserved(cluster):
    checkout, _, _ = cluster
    (checkout / ".venv/.jepa-sync-stamp").unlink()
    _, calls = submit(cluster, "--dependency=afterok:42", "--", "true")
    assert "--dependency=afterok:12345,afterok:42" in calls[-1]


@pytest.mark.parametrize("output", ["logs/%j/run.out", "logs/%x/run.out"])
def test_output_directory_patterns(cluster, output):
    result, calls = submit(cluster, "--output", output, "--", "true", ok=False)
    assert "put %-patterns in the file name, not the directory" in result.stderr
    assert not calls


def test_prep_log_directory(cluster):
    checkout, _, image = cluster
    image.unlink()
    _, calls = submit(cluster, "--output=custom/%j.out", "--", "true")
    assert f"--output={checkout}/outputs/slurm/prep-%j.out" in calls[0]
    assert (checkout / "outputs/slurm").is_dir()
    assert "--output=custom/%j.out" in calls[1]


@pytest.mark.parametrize("prefix", ["", "+", "++", "~"])
def test_hydra_group_sweep(cluster, prefix):
    checkout, _, _ = cluster
    key = prefix + "model/regularizer@model.regularizers.vicreg"
    submit(cluster, "--sweep", "--", "python", "train.py", f"{key}=vicreg,sigreg", "a-b=1,2")
    commands = next((checkout / "outputs/slurm").glob("commands.*")).read_text().splitlines()
    assert [shlex.split(line)[2:] for line in commands] == [
        [f"{key}={value}", f"a-b={number}"] for value in ("vicreg", "sigreg") for number in (1, 2)
    ]


def test_other_registry_image(cluster):
    checkout, env, _ = cluster
    digest = "A1" * 32
    (checkout / "containers/IMAGE").write_text(
        f"registry.example:5000/team/other@sha256:{digest}\n"
    )
    image = Path(env["SIF_DIR"]) / f"other@sha256-{digest}.sif"
    image.touch()
    _, calls = submit(cluster, "--", "true")
    assert len(calls) == 1


def test_tagged_image_reference(cluster):
    checkout, env, _ = cluster
    digest = "b" * 64
    (checkout / "containers/IMAGE").write_text(
        f"registry.example:5000/team/other:cuda13.0@sha256:{digest}\n"
    )
    (Path(env["SIF_DIR"]) / f"other@sha256-{digest}.sif").touch()
    _, calls = submit(cluster, "--", "true")
    assert len(calls) == 1


def test_prep_does_not_inherit_the_gpu_partition(cluster):
    checkout, env, _ = cluster
    (checkout / ".venv/.jepa-sync-stamp").unlink()
    env["SBATCH_PARTITION"] = "gpu"
    _, calls = submit(cluster, "--", "true")
    partitions = Path(env["SBATCH_LOG"] + ".partition").read_text().split()
    assert len(calls) == 2 and partitions == ["-", "gpu"]


def run_job(cluster, **extra):
    """Run run.sbatch with a fake apptainer that records APPTAINER_BIND."""
    checkout, env, image = cluster
    (checkout / ".venv/bin").mkdir(exist_ok=True)
    (checkout / ".venv/bin/python").touch(mode=0o755)
    expected = stamp(checkout)
    (checkout / ".venv/.jepa-sync-stamp").write_text(expected + "\n")
    env.update(
        SIF=str(image),
        SLURM_SUBMIT_DIR=str(checkout),
        SLURM_JOB_ID="1",
        JEPA_EXPECTED_STAMP=expected,
        RUNTIME_LOG=str(checkout / "runtime.log"),
        **extra,
    )
    fake = Path(env["SBATCH_LOG"]).parent / "bin/apptainer"
    fake.write_text('#!/bin/bash\nprintf \'%s\\n\' "$APPTAINER_BIND" >> "$RUNTIME_LOG"\n')
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", "scripts/slurm/run.sbatch", "true"],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    log = checkout / "runtime.log"
    return result, log.read_text().strip().split(",") if log.exists() else []


def test_symlinked_storage_binds_at_its_configured_path(cluster):
    checkout = cluster[0]
    real = checkout.parent / "real-datasets"
    real.mkdir()
    link = checkout.parent / "datasets"
    link.symlink_to(real, target_is_directory=True)
    result, binds = run_job(cluster, DATASET_DIR=str(link))
    assert result.returncode == 0, result.stderr
    assert f"{real.resolve()}:{link}" in binds


def test_an_uncreatable_storage_path_fails_the_job(cluster):
    checkout = cluster[0]
    blocker = checkout.parent / "a-file"
    blocker.write_text("")
    result, binds = run_job(cluster, DATASET_DIR=str(blocker / "datasets"))
    assert result.returncode != 0 and "cannot create DATASET_DIR" in result.stderr
    assert not binds


def test_a_user_bind_keeps_its_destination(cluster):
    checkout = cluster[0]
    data = checkout.parent / "data"
    data.mkdir()
    result, binds = run_job(cluster, DATASET_DIR=str(data), APPTAINER_BIND=f"/elsewhere:{data}")
    assert result.returncode == 0, result.stderr
    assert f"/elsewhere:{data}" in binds and str(data) not in binds


def test_symlinked_storage_inside_checkout_binds_outside_target(cluster):
    checkout = cluster[0]
    real = checkout.parent / "external-datasets"
    real.mkdir()
    (checkout / "data").symlink_to(real, target_is_directory=True)
    result, binds = run_job(cluster, DATASET_DIR=str(checkout / "data"))
    assert result.returncode == 0, result.stderr
    assert str(real.resolve()) in binds


def test_user_bind_destination_skips_creation(cluster):
    checkout = cluster[0]
    blocker = checkout.parent / "a-file"
    blocker.write_text("")
    bad_path = str(blocker / "datasets")
    result, binds = run_job(cluster, DATASET_DIR=bad_path, APPTAINER_BIND=f"/somewhere:{bad_path}")
    assert result.returncode == 0, result.stderr
    assert f"/somewhere:{bad_path}" in binds


def test_colon_in_storage_path_fails(cluster):
    checkout = cluster[0]
    result, binds = run_job(cluster, DATASET_DIR=str(checkout.parent / "a:b"))
    assert result.returncode != 0
    assert "contains ':'" in result.stderr
    assert not binds


def test_colon_in_resolved_storage_target_fails(cluster):
    checkout = cluster[0]
    real = checkout.parent / "a:b"
    real.mkdir()
    (checkout / "data").symlink_to(real, target_is_directory=True)
    result, binds = run_job(cluster, DATASET_DIR=str(checkout / "data"))
    assert result.returncode != 0
    assert "':'" in result.stderr or "resolves to a path with ':'" in result.stderr
    assert not binds


@pytest.mark.parametrize("script", ["run.sbatch", "prep.sbatch"])
@pytest.mark.parametrize("state", ["fresh", "missing", "nonexecutable", "version-changed"])
def test_runtime_binds_and_freshness(cluster, script, state):
    checkout, env, image = cluster
    (checkout / ".python-version").write_text("3.12\n")
    expected = stamp(checkout)
    (checkout / ".venv/.jepa-sync-stamp").write_text(expected + "\n")
    python = checkout / ".venv/bin/python"
    if state == "missing":
        python.unlink()
    elif state == "nonexecutable":
        python.chmod(0o644)
    elif state == "version-changed":
        (checkout / ".python-version").write_text("3.13\n")
    storage = checkout.parent / "storage"
    storage.mkdir()
    env.update(
        UV_CACHE_DIR=str(storage / "uv"),
        DATASET_DIR=str(storage / "datasets"),
        CACHE_ROOT=str(storage),
        WANDB_DIR=str(checkout / "wandb"),
        APPTAINER_BIND=f"{storage},{storage}",
        SIF=str(image),
        SLURM_SUBMIT_DIR=str(checkout),
        SLURM_JOB_ID="12345",
        JEPA_EXPECTED_STAMP=expected,
        JEPA_IMAGE="registry.example/team/base@sha256:" + "a" * 64,
        RUNTIME_LOG=str(checkout / "runtime.jsonl"),
    )
    fake = Path(env["SBATCH_LOG"]).parent / "bin/apptainer"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, sys\n"
        "with open(os.environ['RUNTIME_LOG'], 'a') as f:\n"
        "    f.write(json.dumps([sys.argv[1:], os.environ['APPTAINER_BIND']]) + '\\n')\n"
    )
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", f"scripts/slurm/{script}"],
        cwd=checkout,
        env=env,
        text=True,
        capture_output=True,
    )
    rejected = state == "version-changed" or (script == "run.sbatch" and state != "fresh")
    assert (result.returncode != 0) == rejected, result.stderr
    log = Path(env["RUNTIME_LOG"])
    if rejected:
        assert not log.exists()
        return
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    expected_binds = {
        str(Path(env[name]).resolve())
        for name in (
            "UV_CACHE_DIR",
            "UV_PYTHON_INSTALL_DIR",
            "DATASET_DIR",
            "CACHE_ROOT",
            "SIF_DIR",
        )
    } | {str(checkout.resolve())}
    for _, binds in calls:
        assert set(binds.split(",")) == expected_binds
        assert len(binds.split(",")) == len(expected_binds)
    if script == "prep.sbatch":
        assert any("sync" in args for args, _ in calls) == (state != "fresh")


def test_example_slurm_defaults():
    result = subprocess.run(
        [
            "bash",
            "-c",
            "source scripts/slurm/env.example.sh; "
            'printf "%s\\n" "$SBATCH_PARTITION" "$JEPA_PREP_SBATCH_ARGS"',
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "GPU_PARTITION",
        "--partition=CPU_PARTITION --time=00:30:00",
    ]
    assert "# export SBATCH_ACCOUNT=ACCOUNT" in (ROOT / "scripts/slurm/env.example.sh").read_text()


def test_run_opens_the_venv_lock_read_write():
    """A shared flock on NFS (Torch scratch) needs a readable descriptor; an
    append-only one fails with EBADF, so every task would die before running."""
    text = (ROOT / "scripts/slurm/run.sbatch").read_text()
    assert "exec 8<>.venv/.jepa-sync.lock" in text
    assert "8>>.venv/.jepa-sync.lock" not in text

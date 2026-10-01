"""Exercise bin/ja: dispatch, doctor, and finding the checkout from any invocation."""

import hashlib
import json
import os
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
    """common.sh's stamp(), which the venv freshness line in ja doctor compares."""
    data = b"".join(
        hashlib.sha256((checkout / name).read_bytes()).hexdigest().encode() + b"  -\n"
        for name in ("uv.lock", "pyproject.toml", ".python-version")
        if (checkout / name).exists()
    )
    data += b"".join(arg.encode() + b"\0" for arg in ["--frozen", *args])
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def cluster(tmp_path):
    """A checkout with bin/ja, a current venv, and a Slurm login node around it."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copytree(ROOT / "bin", checkout / "bin")
    shutil.copytree(ROOT / "scripts/slurm", checkout / "scripts/slurm")
    (checkout / "containers").mkdir()
    shutil.copy(ROOT / "containers/IMAGE", checkout / "containers/IMAGE")
    (checkout / "env.sh").write_text("# sourced by the tests\n")
    (checkout / "uv.lock").write_text("lock\n")
    (checkout / "pyproject.toml").write_text("project\n")
    python = checkout / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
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
    fake = bin_dir / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, sys\n"
        "with open(os.environ['SBATCH_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print('12345;cluster')\n"
    )
    fake.chmod(0o755)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["SBATCH_LOG"] = str(tmp_path / "sbatch.jsonl")
    return checkout, env, image


def ja(cluster, *args, cwd=None, ok=True):
    """Run bin/ja from outside the checkout by default: it must find it itself."""
    checkout, env, _ = cluster
    result = subprocess.run(
        [str(checkout / "bin" / "ja"), *args],
        cwd=cwd or checkout.parent,
        env=env,
        text=True,
        capture_output=True,
    )
    if ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
    return result


def without_slurm(cluster):
    """Take the sbatch stub off PATH: the machine looks off-cluster to bin/ja."""
    _, env, _ = cluster
    stub = str(Path(env["SBATCH_LOG"]).parent / "bin")
    env["PATH"] = env["PATH"].removeprefix(f"{stub}:")
    return cluster


def stub_launcher(cluster, exit_code=0):
    """Replace scripts/slurm/submit with a recorder of $PWD and the arguments."""
    checkout, env, _ = cluster
    record = checkout.parent / "launcher.log"
    env["LAUNCHER_LOG"] = str(record)
    (checkout / "scripts/slurm/submit").write_text(
        f'#!/bin/bash\nprintf \'%s\\n\' "$PWD" "$@" >> "$LAUNCHER_LOG"\nexit {exit_code}\n'
    )
    return record


def doctor_lines(result):
    """[(status, message), ...] from ja doctor's one line per check."""
    return [tuple(line.split(None, 1)) for line in result.stdout.splitlines()]


# -- submit ------------------------------------------------------------------------


def test_submit_execs_the_launcher_with_the_arguments_verbatim(cluster):
    record = stub_launcher(cluster, exit_code=7)
    result = ja(cluster, "submit", "--dry-run", "--", "python", "train.py", "a=1 b", ok=False)
    assert result.returncode == 7  # exec: the launcher's status is ja's
    lines = record.read_text().splitlines()
    assert lines[0] == str(cluster[0])
    assert lines[1:] == ["--dry-run", "--", "python", "train.py", "a=1 b"]


def test_submit_runs_the_launcher(cluster):
    _, env, _ = cluster
    ja(cluster, "submit", "--gres=gpu:1", "--", "python", "train.py")
    calls = [json.loads(line) for line in Path(env["SBATCH_LOG"]).read_text().splitlines()]
    assert calls == [
        [
            "--gres=gpu:1",
            "--output=outputs/slurm/%x-%j.out",
            "scripts/slurm/run.sbatch",
            "python",
            "train.py",
        ]
    ]


def test_submit_without_slurm(cluster):
    checkout, _, _ = cluster
    without_slurm(cluster)
    (checkout / "scripts/slurm/submit").write_text("#!/bin/bash\necho launcher ran >&2\nexit 99\n")
    result = ja(cluster, "submit", "--", "true", ok=False)
    assert result.returncode == 1
    assert "login node" in result.stderr
    assert "launcher ran" not in result.stderr


# -- data --------------------------------------------------------------------------


def test_data_runs_the_checkout_venv(cluster):
    checkout, env, _ = cluster
    record = checkout.parent / "data.log"
    env["DATA_LOG"] = str(record)
    (checkout / ".venv/bin/python").write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$PWD" "$@" >> "$DATA_LOG"\nexit 5\n'
    )
    result = ja(cluster, "data", "fetch", "pointmaze", "--dest", "some dir", ok=False)
    assert result.returncode == 5
    lines = record.read_text().splitlines()
    assert lines[0] == str(checkout)
    assert lines[1:] == ["-m", "jepa_agent.hub", "fetch", "pointmaze", "--dest", "some dir"]


def test_data_without_a_venv(cluster):
    checkout, _, _ = cluster
    shutil.rmtree(checkout / ".venv")
    result = ja(cluster, "data", "fetch", "pointmaze", ok=False)
    assert result.returncode == 2
    assert "ja submit" in result.stderr and "uv sync" in result.stderr


# -- doctor ------------------------------------------------------------------------


def test_doctor_ok_on_a_ready_cluster(cluster):
    result = ja(cluster, "doctor")
    lines = doctor_lines(result)
    assert [status for status, _ in lines] == ["ok"] * 6
    assert any("launcher variables" in message for _, message in lines)
    assert any("image SIF present" in message for _, message in lines)
    assert any("stamp current" in message for _, message in lines)
    assert any("sbatch available" in message for _, message in lines)


def test_doctor_warns_when_the_image_is_missing(cluster):
    _, _, image = cluster
    image.unlink()
    result = ja(cluster, "doctor")  # a warn is not a failure
    warns = [message for status, message in doctor_lines(result) if status == "warn"]
    assert len(warns) == 1 and "first ja submit pulls it" in warns[0]


@pytest.mark.parametrize(
    ("breakage", "fragment"),
    [
        ("no env.sh", "env.example.sh"),
        ("env.sh not sourced", "source env.sh"),
        ("invalid image", "invalid containers/IMAGE"),
        ("missing venv", ".venv missing"),
        ("broken venv", "not executable"),
        ("stale stamp", "stamp stale or missing"),
        ("storage under $HOME", "path under $HOME"),
        ("checkout under $HOME", "path under $HOME"),
        ("missing SIF override", "SIF override does not exist"),
    ],
)
def test_doctor_fails(cluster, breakage, fragment):
    checkout, env, image = cluster
    if breakage == "no env.sh":
        (checkout / "env.sh").unlink()
    elif breakage == "env.sh not sourced":
        env.pop("SIF_DIR")
    elif breakage == "invalid image":
        (checkout / "containers/IMAGE").write_text("not-an-image\n")
    elif breakage == "missing venv":
        shutil.rmtree(checkout / ".venv")
    elif breakage == "broken venv":
        (checkout / ".venv/bin/python").chmod(0o644)
    elif breakage == "stale stamp":
        (checkout / "uv.lock").write_text("changed\n")
    elif breakage == "storage under $HOME":
        env["DATASET_DIR"] = env["HOME"] + "/datasets"
    elif breakage == "checkout under $HOME":
        env["HOME"] = str(checkout.parent)
    elif breakage == "missing SIF override":
        env["SIF"] = str(image.parent / "absent.sif")
    result = ja(cluster, "doctor", ok=False)
    assert result.returncode == 1
    fails = [message for status, message in doctor_lines(result) if status == "fail"]
    assert len(fails) == 1, doctor_lines(result)
    assert fragment in fails[0]


def test_doctor_off_cluster_skips_slurm_checks(cluster):
    checkout, _, _ = cluster
    without_slurm(cluster)
    result = ja(cluster, "doctor")
    lines = doctor_lines(result)
    assert [status for status, _ in lines] == ["note", "ok", "ok"]
    assert "off-cluster" in lines[0][1]
    # the stamp is written by cluster prep jobs, so its absence is not a finding here
    (checkout / ".venv/.jepa-sync-stamp").unlink()
    result = ja(cluster, "doctor")
    assert [status for status, _ in doctor_lines(result)] == ["note", "ok", "ok"]


def test_doctor_off_cluster_still_checks_the_venv(cluster):
    checkout, _, _ = cluster
    without_slurm(cluster)
    shutil.rmtree(checkout / ".venv")
    result = ja(cluster, "doctor", ok=False)
    assert result.returncode == 1
    assert [message for status, message in doctor_lines(result) if status == "fail"] == [
        ".venv missing — the first ja submit builds it in a prep job; locally: uv sync"
    ]


# -- usage -------------------------------------------------------------------------


@pytest.mark.parametrize("args", [[], ["help"], ["-h"], ["--help"]])
def test_help(cluster, args):
    result = ja(cluster, *args)
    assert "usage: ja" in result.stdout
    for subcommand in ("submit", "data", "doctor", "bench"):
        assert subcommand in result.stdout
    assert not result.stderr


def test_unknown_subcommand(cluster):
    result = ja(cluster, "frobnicate", ok=False)
    assert result.returncode == 2
    assert "usage: ja" in result.stderr
    assert not result.stdout


def test_bench_is_stage_two(cluster):
    result = ja(cluster, "bench", "run", "spec.yaml", ok=False)
    assert result.returncode == 2
    assert "not yet" in result.stderr and "#76" in result.stderr


# -- finding the checkout ----------------------------------------------------------


def test_symlinked_onto_path(cluster):
    """A symlink on PATH, even a chain of them, still finds the checkout root."""
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    onpath = checkout.parent / "onpath"
    onpath.mkdir()
    (onpath / "direct").symlink_to(checkout / "bin" / "ja")
    (onpath / "chained").symlink_to(onpath / "direct")
    env["PATH"] = f"{onpath}:{env['PATH']}"
    for name in ("direct", "chained"):
        result = subprocess.run(
            [name, "submit", "--", "true"],
            cwd=str(checkout.parent),
            env=env,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"] * 2


def test_called_by_relative_path(cluster):
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    result = subprocess.run(
        ["bin/ja", "submit", "--", "true"],
        cwd=str(checkout),
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"]

import hashlib
import os
import shutil
import sys
from pathlib import Path

import pytest

# Make tests/training/training_helpers importable by name from every test
# directory, including from hydra _target_ strings resolved inside the code
# under test.
sys.path.insert(0, str(Path(__file__).parent / "training"))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARGS = ["--all-extras", "--no-extra", "envs-isaaclab"]


def _storage_vars():
    """Return the launcher storage list from scripts/slurm/common.sh."""
    text = (ROOT / "scripts/slurm/common.sh").read_text()
    start = text.index("STORAGE_VARS=(") + len("STORAGE_VARS=(")
    end = text.index(")", start)
    return text[start:end].split()


def _stamp(checkout, args=DEFAULT_ARGS):
    """common.sh's stamp(), which the venv freshness checks compare."""
    data = b"".join(
        hashlib.sha256((checkout / name).read_bytes()).hexdigest().encode() + b"  -\n"
        for name in ("uv.lock", "pyproject.toml", ".python-version")
        if (checkout / name).exists()
    )
    data += b"".join(arg.encode() + b"\0" for arg in ["--frozen", *args])
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(autouse=True)
def _forget_cached_video_decoders():
    """Drop the per-process video decoders a test opened. A passing test's tmp_path is
    deleted at teardown (tmp_path_retention_policy) and pytest then hands the next test
    the same directory name, where a decoder cached by path would read the old file."""
    yield
    video_io = sys.modules.get("jepa_agent.data.video_io")
    if video_io is not None:
        video_io._DECODERS.clear()


# conftest.py cannot be imported by name (each suite directory has its own), so
# the helpers reach the tests as fixtures.
@pytest.fixture(scope="session")
def stamp():
    return _stamp


@pytest.fixture(scope="session")
def default_args():
    """The venv sync arguments every prep job uses (common.sh's default)."""
    return DEFAULT_ARGS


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
    (checkout / ".venv/.jepa-sync-stamp").write_text(_stamp(checkout) + "\n")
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

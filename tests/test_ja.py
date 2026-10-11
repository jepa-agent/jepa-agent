"""Exercise bin/ja: dispatch, doctor, and finding the checkout from any invocation."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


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


def without_a_launcher_tool(cluster, tool):
    """Take one launcher tool off PATH, leaving only what bin/ja itself runs."""
    _, env, _ = cluster
    stubs = Path(env["HOME"]).parent / "tools"
    stubs.mkdir()
    for name in ("dirname", "sed", "cut", "cat", "realpath", "sha256sum"):
        if name != tool:
            source = shutil.which(name)
            assert source is not None
            (stubs / name).symlink_to(source)
    env["PATH"] = f"{stubs}:{Path(env['SBATCH_LOG']).parent / 'bin'}"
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


def tree(root):
    """One entry per file, link and directory under root: its mode and content."""
    state = {}
    for path in sorted(root.rglob("*")):
        where = str(path.relative_to(root))
        if path.is_symlink():
            state[where] = f"link {os.readlink(path)}"
        elif path.is_dir():
            state[where] = "dir"
        else:
            state[where] = f"{oct(path.stat().st_mode)} {path.read_bytes()!r}"
    return state


def doctor(cluster, **kwargs):
    """Run ja doctor, asserting it calls no sbatch and changes no file."""
    checkout, env, _ = cluster
    before = tree(checkout.parent)
    result = ja(cluster, "doctor", **kwargs)
    assert not Path(env["SBATCH_LOG"]).exists(), "ja doctor called sbatch"
    assert tree(checkout.parent) == before, "ja doctor changed the filesystem"
    return result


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


# -- bench -------------------------------------------------------------------------


def a_stub_venv(cluster, log_name):
    """Replace the checkout venv's python with a recorder of $PWD and the arguments."""
    checkout, env, _ = cluster
    record = checkout.parent / log_name
    env["BENCH_LOG"] = str(record)
    (checkout / ".venv/bin/python").write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$PWD" "$@" >> "$BENCH_LOG"\nexit 6\n'
    )
    return record


@pytest.mark.parametrize("subcommand", ["run", "table"])
def test_bench_runs_the_checkout_venv(cluster, subcommand):
    checkout, _, _ = cluster
    record = a_stub_venv(cluster, "bench.log")
    result = ja(cluster, "bench", subcommand, "spec.yaml", "--format", "md", ok=False)
    assert result.returncode == 6  # exec: the module's status is ja's
    lines = record.read_text().splitlines()
    assert lines[0] == str(checkout)
    assert lines[1:] == ["-m", "jepa_agent.bench", subcommand, "spec.yaml", "--format", "md"]


def test_bench_without_a_venv(cluster):
    checkout, _, _ = cluster
    shutil.rmtree(checkout / ".venv")
    result = ja(cluster, "bench", "run", "spec.yaml", ok=False)
    assert result.returncode == 2
    assert "ja submit" in result.stderr and "uv sync" in result.stderr


# -- model -------------------------------------------------------------------------


def test_model_dispatches_push_and_fetch_through_the_hub_cli(cluster):
    """`model push`/`model fetch` run the Hub CLI's model group from the
    checkout venv, like `ja data` — transfers, fine anywhere."""
    checkout, _, _ = cluster
    record = a_stub_venv(cluster, "model.log")
    for args in (
        ("push", "export", "--name", "m", "--license", "mit"),
        ("fetch", "m@v1"),
    ):
        result = ja(cluster, "model", *args, ok=False)
        assert result.returncode == 6  # exec: the module's status is ja's
    lines = record.read_text().splitlines()
    assert lines == [
        str(checkout),
        "-m",
        "jepa_agent.hub",
        "model",
        "push",
        "export",
        "--name",
        "m",
        "--license",
        "mit",
        str(checkout),
        "-m",
        "jepa_agent.hub",
        "model",
        "fetch",
        "m@v1",
    ]


def test_model_export_refuses_to_run_on_a_login_node(cluster):
    """Export loads the checkpoint and rebuilds the model — compute, not
    login-node work. On a login node ja refuses it and names the submit
    command to run instead, with the arguments as they were passed."""
    _, env, _ = cluster
    result = ja(cluster, "model", "export", "ckpt dir/weights.pt", "out dir", ok=False)
    assert result.returncode == 1
    assert "compute" in result.stderr and "login-node work" in result.stderr
    # the command names the module and the arguments as they were passed,
    # shell-quoted — and not the subcommand word itself
    assert (
        "bin/ja submit -- python -m jepa_agent.models.export ckpt\\ dir/weights.pt out\\ dir"
        in result.stderr
    )
    assert not Path(env["SBATCH_LOG"]).exists()  # nothing was submitted either
    assert "training.export_weights" in result.stderr  # the trainer path, named


def test_model_export_runs_inside_a_job_and_off_cluster(cluster):
    """Inside a Slurm job the export CLI runs like any other subcommand, and
    so does it off-cluster, where there is no login node to spare."""
    checkout, env, _ = cluster
    record = a_stub_venv(cluster, "export.log")
    env["SLURM_JOB_ID"] = "12345"  # submitted work, not a login node
    result = ja(cluster, "model", "export", "ckpt.pt", "out", ok=False)
    assert result.returncode == 6  # exec: the module's status is ja's
    without_slurm(cluster)  # no sbatch: a laptop
    result = ja(cluster, "model", "export", "ckpt.pt", "out", ok=False)
    assert result.returncode == 6
    assert (
        record.read_text().splitlines()
        == [
            str(checkout),
            "-m",
            "jepa_agent.models.export",
            "ckpt.pt",
            "out",
        ]
        * 2
    )


def test_model_without_a_venv(cluster):
    checkout, _, _ = cluster
    shutil.rmtree(checkout / ".venv")
    result = ja(cluster, "model", "fetch", "m", ok=False)
    assert result.returncode == 2
    assert "ja submit" in result.stderr and "uv sync" in result.stderr


def test_model_rejects_an_unknown_subcommand(cluster):
    result = ja(cluster, "model", "frobnicate", ok=False)
    assert result.returncode == 2
    assert "usage: ja" in result.stderr
    assert not result.stdout


# -- doctor ------------------------------------------------------------------------


def test_doctor_ok_on_a_ready_cluster(cluster):
    result = doctor(cluster)
    lines = doctor_lines(result)
    # the artifacts line is a note: the cluster fixture sets no JEPA_ARTIFACTS,
    # and only benchmark suites need one
    assert [status for status, _ in lines] == ["ok", "ok", "note", "ok", "ok", "ok", "ok", "ok"]
    assert any("launcher variables" in message for _, message in lines)
    assert any("realpath and sha256sum" in message for _, message in lines)
    assert any("JEPA_ARTIFACTS unset" in message for _, message in lines)
    assert any("image SIF present" in message for _, message in lines)
    assert any("stamp current" in message for _, message in lines)
    assert any("no path under" in message for _, message in lines)
    assert any("sbatch available" in message for _, message in lines)


def test_doctor_ok_when_the_artifacts_dir_is_set(cluster):
    checkout, env, _ = cluster
    artifacts = checkout.parent / "artifacts"
    artifacts.mkdir()
    env["JEPA_ARTIFACTS"] = str(artifacts)
    result = doctor(cluster)
    lines = doctor_lines(result)
    assert [status for status, _ in lines] == ["ok"] * 8
    assert any(f"JEPA_ARTIFACTS present ({artifacts})" in message for _, message in lines)


def test_doctor_warns_when_the_artifacts_dir_is_not_a_directory(cluster):
    _, env, _ = cluster
    env["JEPA_ARTIFACTS"] = str(Path(env["HOME"]) / ".." / "not-a-dir")
    result = doctor(cluster)  # a warn is not a failure
    warns = [message for status, message in doctor_lines(result) if status == "warn"]
    assert len(warns) == 1 and "not a directory" in warns[0]


def test_doctor_warns_on_a_fresh_cluster_clone(cluster):
    """A fresh clone has no venv and no SIF: the first submit builds both."""
    checkout, _, image = cluster
    shutil.rmtree(checkout / ".venv")
    image.unlink()
    result = doctor(cluster)  # warns, not a failure
    lines = doctor_lines(result)
    assert not [status for status, _ in lines if status == "fail"]
    warns = [message for status, message in lines if status == "warn"]
    assert len(warns) == 2
    assert any("image SIF missing" in message for message in warns)
    assert any(".venv missing" in message for message in warns)


def test_doctor_warns_when_the_image_is_missing(cluster):
    _, _, image = cluster
    image.unlink()
    result = doctor(cluster)  # a warn is not a failure
    warns = [message for status, message in doctor_lines(result) if status == "warn"]
    assert len(warns) == 1 and "first ja submit pulls it" in warns[0]


@pytest.mark.parametrize(
    ("breakage", "fragment"),
    [
        ("broken venv", "not executable"),
        ("stale stamp", "stamp stale or missing"),
    ],
)
def test_doctor_warns_when_submit_will_rebuild(cluster, breakage, fragment):
    """On a cluster the next ja submit rebuilds these in a prep job."""
    checkout, _, _ = cluster
    if breakage == "broken venv":
        (checkout / ".venv/bin/python").chmod(0o644)
    else:
        (checkout / "uv.lock").write_text("changed\n")
    result = doctor(cluster)  # a warn is not a failure
    warns = [message for status, message in doctor_lines(result) if status == "warn"]
    assert len(warns) == 1, doctor_lines(result)
    assert fragment in warns[0]


@pytest.mark.parametrize(
    ("breakage", "fragment"),
    [
        ("env.sh not sourced", "source env.sh"),
        ("no env.sh, no variables", "env.example.sh"),
        ("invalid image", "invalid containers/IMAGE"),
        ("no IMAGE file", "invalid containers/IMAGE"),
        ("storage under $HOME", "path under $HOME"),
        ("checkout under $HOME", "path under $HOME"),
        ("derived SIF under $HOME", "path under $HOME"),
        ("relative storage path", "use an absolute path"),
        ("missing SIF override", "SIF override does not exist"),
    ],
)
def test_doctor_fails(cluster, breakage, fragment):
    checkout, env, image = cluster
    if breakage == "env.sh not sourced":
        env.pop("SIF_DIR")
    elif breakage == "no env.sh, no variables":
        (checkout / "env.sh").unlink()
        env.pop("SIF_DIR")
    elif breakage == "invalid image":
        (checkout / "containers/IMAGE").write_text("not-an-image\n")
    elif breakage == "no IMAGE file":
        (checkout / "containers/IMAGE").unlink()
    elif breakage == "storage under $HOME":
        env["DATASET_DIR"] = env["HOME"] + "/datasets"
    elif breakage == "checkout under $HOME":
        env["HOME"] = str(checkout.parent)
    elif breakage == "derived SIF under $HOME":
        home = Path(env["HOME"])
        home.mkdir()
        (home / "image.sif").touch()
        image.unlink()
        image.symlink_to(home / "image.sif")
    elif breakage == "relative storage path":
        env["DATASET_DIR"] = "datasets"
    elif breakage == "missing SIF override":
        env["SIF"] = str(image.parent / "absent.sif")
    result = doctor(cluster, ok=False)
    assert result.returncode == 1
    fails = [message for status, message in doctor_lines(result) if status == "fail"]
    assert len(fails) == 1, doctor_lines(result)
    assert fragment in fails[0]
    if breakage == "derived SIF under $HOME":
        assert str(image) in fails[0]  # the derived SIF, not just SIF_DIR, is flagged


def test_doctor_notes_a_missing_env_sh_when_the_variables_are_set(cluster):
    checkout, _, _ = cluster
    (checkout / "env.sh").unlink()
    result = doctor(cluster)
    notes = [message for status, message in doctor_lines(result) if status == "note"]
    assert any("no env.sh" in message for message in notes)
    assert any("JEPA_ARTIFACTS unset" in message for message in notes)  # the other note


@pytest.mark.parametrize("tool", ["realpath", "sha256sum"])
def test_doctor_on_a_cluster_without_a_launcher_tool(cluster, tool):
    without_a_launcher_tool(cluster, tool)
    result = doctor(cluster, ok=False)
    lines = doctor_lines(result)
    fails = [message for status, message in lines if status == "fail"]
    assert fails == [f"no {tool} on PATH — submit needs it (docs/cluster.md)"]
    if tool == "realpath":
        # Resolving $HOME paths needs realpath: without it no ok may be claimed.
        assert not any(status == "ok" and "no path under" in message for status, message in lines)


def test_doctor_off_cluster_skips_slurm_checks(cluster):
    checkout, _, _ = cluster
    without_slurm(cluster)
    result = doctor(cluster)
    lines = doctor_lines(result)
    assert [status for status, _ in lines] == ["note", "ok", "ok"]
    assert "off-cluster" in lines[0][1]
    # the stamp is written by cluster prep jobs, so its absence is not a finding here
    (checkout / ".venv/.jepa-sync-stamp").unlink()
    result = doctor(cluster)
    assert [status for status, _ in doctor_lines(result)] == ["note", "ok", "ok"]


@pytest.mark.parametrize("breakage", ["missing", "not executable"])
def test_doctor_off_cluster_still_checks_the_venv(cluster, breakage):
    checkout, _, _ = cluster
    without_slurm(cluster)
    if breakage == "missing":
        shutil.rmtree(checkout / ".venv")
        message = ".venv missing — build it with uv sync"
    else:
        (checkout / ".venv/bin/python").chmod(0o644)
        message = ".venv/bin/python is not executable — rebuild it with uv sync"
    result = doctor(cluster, ok=False)
    assert result.returncode == 1
    assert [m for s, m in doctor_lines(result) if s == "fail"] == [message]


# -- usage -------------------------------------------------------------------------


@pytest.mark.parametrize("args", [[], ["help"], ["-h"], ["--help"]])
def test_help(cluster, args):
    result = ja(cluster, *args)
    assert "usage: ja" in result.stdout
    for subcommand in ("submit", "data", "model", "doctor", "bench"):
        assert subcommand in result.stdout
    assert not result.stderr


def test_unknown_subcommand(cluster):
    result = ja(cluster, "frobnicate", ok=False)
    assert result.returncode == 2
    assert "usage: ja" in result.stderr
    assert not result.stdout


def test_doctor_with_extra_arguments(cluster):
    result = ja(cluster, "doctor", "extra", ok=False)
    assert result.returncode == 2
    assert "usage: ja" in result.stderr
    assert not result.stdout


# -- finding the checkout ----------------------------------------------------------


def run_ja(argv, cwd, env):
    return subprocess.run(argv, cwd=str(cwd), env=env, text=True, capture_output=True)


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
        result = run_ja([name, "submit", "--", "true"], checkout.parent, env)
        assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"] * 2


def test_called_by_relative_path(cluster):
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    result = run_ja(["bin/ja", "submit", "--", "true"], checkout, env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"]


def test_relative_symlink_target(cluster):
    """A symlink whose target is relative resolves against the link's directory."""
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    onpath = checkout.parent / "onpath"
    onpath.mkdir()
    (onpath / "ja").symlink_to(Path(f"../{checkout.name}/bin/ja"))
    result = run_ja(["./ja", "submit", "--", "true"], onpath, env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"]


def test_symlinked_bin_directory(cluster):
    """A symlink to bin/ itself: the root is bin's real parent, not the link's."""
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    alias = checkout.parent / "alias"
    alias.symlink_to(checkout / "bin", target_is_directory=True)
    result = run_ja([str(alias / "ja"), "submit", "--", "true"], checkout.parent, env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"]


def test_a_checkout_path_with_a_space(cluster):
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    spaced = shutil.copytree(checkout, checkout.parent / "check out")
    result = run_ja([str(spaced / "bin" / "ja"), "submit", "--", "true"], checkout.parent, env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(spaced), "--", "true"]


def test_a_set_cdpath(cluster):
    """cd must not search $CDPATH (and print where it landed) on the way."""
    record = stub_launcher(cluster)
    checkout, env, _ = cluster
    env["CDPATH"] = str(checkout)
    result = run_ja(["bin/ja", "submit", "--", "true"], checkout, env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [str(checkout), "--", "true"]

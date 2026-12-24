"""jepa_agent.bench: suite specs, submission, tasks, records, and tables.

The submission tests run the real ``scripts/slurm/submit`` against the fake
sbatch of the cluster fixture (tests/conftest.py); the task tests drive the
generated task lines by hand; one test runs a whole line end to end through
``bash -c`` against a tiny hydra entry, and one runs the first line inside the
sbatch stub itself, before submit returns. The tests that resolve a dataset
revision run ``run_suite`` in this process, so the mocked Hub of ``a_hub``
answers the one call submit makes. No torch is needed anywhere.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jepa_agent import bench
from jepa_agent.hub import WEIGHTS_FILE, sha256_file

ROOT = Path(__file__).resolve().parents[1]

#: a minimal planning entry: the config keys bench pins, hydra's chdir, and
#: final_eval metrics that depend on the seed and one override
TINY_ENTRY = '''\
"""A tiny planning entry for tests: composes a config, logs final metrics."""
import json
import sys

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="configs", config_name="plan_cem", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if cfg.seed == 102:  # the failing seed: a failed entry must leave no record
        sys.exit(3)
    with open("logs.json", "w") as f:
        f.write(
            json.dumps(
                {"final_eval/success_rate": cfg.seed % 10 / 100, "final_eval/mean_dist": 1.5}
            )
            + "\\n"
        )


if __name__ == "__main__":
    main()
'''

TINY_CONFIG = """\
seed: 0
ckpt_path: null
task_source: dset
task_spec_path: null
n_evals: 50
dataset:
  data_path: /data/point_maze
hydra:
  job:
    chdir: true
"""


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


def a_tiny_entry(checkout: Path) -> None:
    """The tiny planning entry and its config, which the specs point at."""
    (checkout / "projects/dummy/plan.py").write_text(TINY_ENTRY)
    configs = checkout / "projects/dummy/configs"
    configs.mkdir()
    (configs / "plan_cem.yaml").write_text(TINY_CONFIG)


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


def record_env(**extra: str) -> dict:
    """The environment a task runs in: no image, unless a test provides one."""
    env = {name: value for name, value in os.environ.items() if name not in ("SIF", "JEPA_IMAGE")}
    env.update(extra)
    return env


# -- the suite spec ----------------------------------------------------------------


MATRIX = ROOT / "projects" / "ja-benchmark-v0" / "suites"


@pytest.fixture(scope="module")
def v0_specs(tmp_path_factory):
    """The suite specs the committed v0 matrix expands to."""
    return bench.expand_matrix(MATRIX, tmp_path_factory.mktemp("v0"))


def test_the_committed_matrix_expands_to_every_suite(v0_specs):
    specs = [bench.load_spec(p) for p in v0_specs]
    # 130 on the hardest tasks, 120 on the first-person mazes' easier levels
    assert len(specs) == 250
    assert len({s.suite for s in specs}) == 250
    for spec in specs:
        assert spec.entry == "projects/ja-benchmark-v0/plan.py"
        assert spec.config == "plan_mpc"
        assert spec.eval_seeds == [100, 101, 102]
        # every model and task file is pinned on the Hub at a commit
        assert re.fullmatch(
            r"hf://jepa-agent/model-zoo@[0-9a-f]{40}/\w+/\w+/ja-v0(-\d+traj)?", spec.ckpt_path
        )
        assert re.match(r"hf://jepa-agent/ja-benchmark@[0-9a-f]{40}/", spec.task_file)
        # the training data is public: a jepa-agent repo or a local collection
        assert spec.data_path.startswith(("hf://jepa-agent/", "${DATASET_DIR}/")), spec.data_path
        assert sorted(spec.task_sha256) == ["100", "101", "102"]


#: one suite per environment family: env name, objective mode, action bounds
V0_PROTOCOLS = {
    "v0-umaze-hard-svreg-cem": ("point_maze", "all", None),
    "v0-medmaze-hard-sg-gd": ("point_maze_medium", "all", None),
    "v0-pusht-seg25-sg_str-cem": ("pusht", "staged", None),
    "v0-cube-seg25-sigreg-gd": ("ogbench_cube_single", "all", None),
    "v0-reacher-random-slow_svreg-cem": ("dmc_reacher_hard", "all", [-1, -1]),
    "v0-egoumaze-16traj-hard-svreg-gd": ("point_maze", "all", [-1, -1]),
    "v0-egomedmaze-1traj-hard-sg-cem": ("point_maze_medium", "all", [-1, -1]),
}


@pytest.mark.parametrize("suite", sorted(V0_PROTOCOLS))
def test_a_v0_suite_composes(monkeypatch, tmp_path, v0_specs, suite):
    """A suite's task line composes: its config with the spec's overrides and
    the ones `run` adds, exactly as the array task passes them."""
    from hydra import compose, initialize_config_dir

    monkeypatch.setenv("DATASET_DIR", "/scratch/user/datasets")
    spec = bench.load_spec(next(p for p in v0_specs if p.stem == suite), expand=True)
    env, mode, low = V0_PROTOCOLS[suite]
    argv = shlex.split(
        bench.task_command(
            spec, ROOT, spec.eval_seeds[0], tmp_path / "run", spec.data_path, spec.ckpt_path
        )
    )
    start = argv.index(spec.entry)
    args = argv[start + 1 : argv.index("&&", start)]
    assert args[0] == f"--config-name={spec.config}"
    overrides = [a for a in args[1:] if not a.startswith("hydra.")]
    config_dir = (ROOT / spec.entry).parent / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name=spec.config, overrides=overrides)
    assert cfg.task_source == "file"
    assert cfg.seed == spec.eval_seeds[0]
    assert (cfg.env.name, cfg.objective.mode) == (env, mode)
    assert (cfg.env.kwargs.get("view") == "egocentric") == ("-ego" in suite)
    assert cfg.planner.name == suite.rsplit("-", 1)[1]
    assert (list(cfg.raw_action_low) if cfg.raw_action_low is not None else None) == low
    assert cfg.success_check == "block_end"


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
        ("dataset", {"data_path": "/d", "revision": ""}),
        ("dataset", {"data_path": "/d", "tag": "v1"}),
        ("dataset", {"data_path": "hf://orgonly", "revision": None}),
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


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("suite", "maze\n"),
        ("entry", "plan.py\r"),
        ("dataset", {"data_path": "/data\n", "revision": None}),
        ("tasks", {"file": "tasks\n.npz", "sha256": "0" * 64}),
        ("overrides", ["env=point_maze\n"]),
        ("sbatch", ["--mem=64G\n"]),
    ],
)
def test_a_spec_rejects_line_breaks(tmp_path, where, value):
    """A commands file holds one task per line; a line break would split one."""
    body = spec_body(tmp_path)
    body[where] = value
    with pytest.raises(bench.BenchError, match="line break"):
        bench.load_spec(dump_spec(tmp_path, body))


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("suite", "ma'ze"),
        ("dataset", {"data_path": "/da'ta", "revision": None}),
        ("tasks", {"file": "ta'sks.npz", "sha256": "0" * 64}),
        ("checkpoint", {"path": "mod'el.pt", "sha256": "0" * 64}),
    ],
)
def test_a_spec_rejects_values_bench_cannot_quote_for_hydra(tmp_path, where, value):
    """Bench quotes the values it generates as hydra strings; a single quote
    cannot be carried that way."""
    body = spec_body(tmp_path)
    body[where] = value
    with pytest.raises(bench.BenchError, match="single quote"):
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
        " seed=5",  # whitespace must not slip the check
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


def test_a_spec_sbatch_list_takes_resource_options(tmp_path):
    body = spec_body(tmp_path)
    body["sbatch"] = [
        "--mem=64G",
        "--partition=cpu",
        "--cpus-per-task=8",
        "-t",
        "1:00:00",
        "-q",
        "high",
        "--comment",
        "bench",
        "--gres=gpu:1",
    ]
    spec = bench.load_spec(dump_spec(tmp_path, body))
    assert spec.sbatch == [
        "--mem=64G",
        "--partition=cpu",
        "--cpus-per-task=8",
        "--time=1:00:00",
        "--qos=high",
        "--comment=bench",
        "--gres=gpu:1",
    ]


@pytest.mark.parametrize(
    ("sbatch", "normalized"),
    [
        # submit would read the bare --dry-run as its own flag; one token keeps
        # the comment a comment
        (["--comment", "--dry-run"], ["--comment=--dry-run"]),
        (["-t4:00:00"], ["--time=4:00:00"]),
        (["--time", "4:00:00"], ["--time=4:00:00"]),
    ],
)
def test_a_spec_sbatch_value_that_looks_like_an_option_stays_a_value(tmp_path, sbatch, normalized):
    body = spec_body(tmp_path)
    body["sbatch"] = sbatch
    spec = bench.load_spec(dump_spec(tmp_path, body))
    assert spec.sbatch == normalized


@pytest.mark.parametrize(
    "sbatch",
    [
        ["--commands", "/other/commands.txt"],  # would replace the generated tasks
        ["--output=elsewhere.out"],
        ["--array=0-1"],
        ["--dry-run"],
        ["--max-parallel", "2"],
        ["--sweep"],
        ["-J", "name"],
        ["--dependency=afterok:1"],
        ["--mem"],  # a value is missing
        ["--gres=gpu:1", "stray"],
        [""],
    ],
)
def test_a_spec_sbatch_list_is_resource_options_only(tmp_path, sbatch):
    body = spec_body(tmp_path)
    body["sbatch"] = sbatch
    with pytest.raises(bench.BenchError, match=r"not allowed|not an option name|needs a value"):
        bench.load_spec(dump_spec(tmp_path, body))


@pytest.mark.parametrize(
    ("data_path", "revision", "expected_path", "expected_revision"),
    [
        ("hf://org/name", "v1", "hf://org/name@v1", "v1"),
        ("hf://org/name@v1", "v1", "hf://org/name@v1", "v1"),
        ("hf://org/name@v1", None, "hf://org/name@v1", "v1"),
        ("/data/point_maze", "v1", "/data/point_maze", "v1"),  # local: kept, unverified
    ],
)
def test_one_dataset_revision_authority(
    tmp_path, data_path, revision, expected_path, expected_revision
):
    """dataset.revision is the authority: set, an hf:// path gets it appended;
    unset, a revision pinned in the path is the one recorded."""
    spec = bench.load_spec(
        write_spec(tmp_path, dataset={"data_path": data_path, "revision": revision})
    )
    assert spec.data_path == expected_path
    assert spec.revision == expected_revision


def test_a_revision_conflicting_with_the_data_path_is_refused(tmp_path):
    body = spec_body(tmp_path)
    body["dataset"] = {"data_path": "hf://org/name@v2", "revision": "v1"}
    with pytest.raises(bench.BenchError, match="conflicts"):
        bench.load_spec(dump_spec(tmp_path, body))


def test_a_separate_revision_cannot_be_misread_as_a_dataset_folder(tmp_path):
    spec = write_spec(tmp_path, dataset={"data_path": "hf://org/name", "revision": "feature/x"})
    with pytest.raises(bench.BenchError, match="revision with a slash"):
        bench.load_spec(spec)


# -- ${NAME} in spec paths -----------------------------------------------------------


def a_spec_naming_variables(artifacts: Path) -> dict:
    """The three path sections of a spec whose paths name environment
    variables, around real files under ``artifacts``."""
    for name, content in (("task_spec.npz", b"tasks"), ("model.pt", b"weights")):
        path = artifacts / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return {
        "dataset": {"data_path": "${DATASET_DIR}/point_maze", "revision": None},
        "tasks": {
            "file": "${JEPA_ARTIFACTS}/task_spec.npz",
            "sha256": sha256_file(artifacts / "task_spec.npz"),
        },
        "checkpoint": {
            "path": "${JEPA_ARTIFACTS}/model.pt",
            "sha256": sha256_file(artifacts / "model.pt"),
        },
    }


def test_run_expands_each_path_field_from_the_submitting_shell(cluster, tmp_path):
    """A committed spec names no user's directories: `${NAME}` in the three
    path fields is expanded against the submitting shell, and the manifest and
    the spec snapshot record both texts."""
    checkout, env, _ = cluster
    artifacts = tmp_path / "artifacts"
    datasets = tmp_path / "datasets"
    spec = write_spec(checkout, **a_spec_naming_variables(artifacts))
    env = {**env, "DATASET_DIR": str(datasets), "JEPA_ARTIFACTS": str(artifacts)}
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    root = Path(result.stdout.strip().splitlines()[-1]).parent

    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["spec"]["data_path"] == str(datasets / "point_maze")
    assert manifest["spec"]["task_file"] == str(artifacts / "task_spec.npz")
    assert manifest["spec"]["ckpt_path"] == str(artifacts / "model.pt")
    assert manifest["spec"]["expanded_from"] == {
        "dataset.data_path": "${DATASET_DIR}/point_maze",
        "tasks.file": "${JEPA_ARTIFACTS}/task_spec.npz",
        "checkpoint.path": "${JEPA_ARTIFACTS}/model.pt",
    }
    assert manifest["dataset"]["commit"]["unavailable"] == (
        "local data path: the revision is not verified"
    )  # the expanded path is what runs, and it is a local one

    for line in (root / "commands.txt").read_text().splitlines():
        assert f"dataset.data_path='{datasets / 'point_maze'}'" in shlex.split(line)
        assert f"task_spec_path='{artifacts / 'task_spec.npz'}'" in shlex.split(line)
        assert f"ckpt_path='{artifacts / 'model.pt'}'" in shlex.split(line)

    # the snapshot holds the expanded paths and the originals, and loading it
    # again — expanded or not — changes nothing
    snapshot = bench.load_spec(root / "spec.yaml")
    assert snapshot.ckpt_path == str(artifacts / "model.pt")
    assert snapshot.expanded_from["checkpoint.path"] == "${JEPA_ARTIFACTS}/model.pt"
    assert bench.load_spec(root / "spec.yaml", expand=True) == snapshot


def test_a_task_runs_the_whole_line_without_the_variables(cluster, tmp_path):
    """The whole task chain — begin, the entry, end, record — runs on the
    snapshot's expanded paths, with the variables the spec named absent from
    the task's environment."""
    checkout, env, _ = cluster
    artifacts = tmp_path / "artifacts"
    spec = write_spec(checkout, overrides=["n_evals=50"], **a_spec_naming_variables(artifacts))
    a_tiny_entry(checkout)
    submit_env = {
        **env,
        "DATASET_DIR": str(tmp_path / "datasets"),
        "JEPA_ARTIFACTS": str(artifacts),
    }
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=submit_env
    )
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    line = (root / "commands.txt").read_text().splitlines()[0]

    done = subprocess.run(
        ["bash", "-c", line], cwd=checkout, env=env, text=True, capture_output=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads((root / "seed100" / "record.json").read_text())
    assert record["config"]["ckpt_path"] == str(artifacts / "model.pt")
    assert record["config"]["task_spec_path"] == str(artifacts / "task_spec.npz")
    assert record["config"]["dataset"]["data_path"] == str(tmp_path / "datasets/point_maze")
    assert record["provenance"]["task_sha256"] == sha256_file(artifacts / "task_spec.npz")
    assert record["provenance"]["checkpoint_sha256"] == sha256_file(artifacts / "model.pt")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_run_refuses_a_path_whose_variable_is_unset_or_empty(cluster, tmp_path, value):
    checkout, env, _ = cluster
    artifacts = tmp_path / "artifacts"
    spec = write_spec(checkout, **a_spec_naming_variables(artifacts))
    submit_env = {**env, "DATASET_DIR": str(tmp_path / "datasets")}
    if value is not None:
        submit_env["JEPA_ARTIFACTS"] = value
    result = run_cli(
        "run",
        str(spec),
        "--bench-dir",
        str(tmp_path / "bench"),
        cwd=checkout,
        env=submit_env,
        ok=False,
    )
    assert "tasks.file" in result.stderr and "${JEPA_ARTIFACTS}" in result.stderr
    assert "unset or empty" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()  # nothing was submitted
    assert not (tmp_path / "bench").exists()


@pytest.mark.parametrize(
    "path",
    [
        "$JEPA_ARTIFACTS/model.pt",  # $NAME, not ${NAME}
        "${jepa_artifacts}/model.pt",  # lowercase: no variable bench expands
        "/artifacts/a$.pt",  # a literal $ mid-path
    ],
)
def test_a_dollar_that_is_not_a_name_is_refused(tmp_path, monkeypatch, path):
    monkeypatch.setenv("JEPA_ARTIFACTS", "/artifacts")
    body = spec_body(tmp_path)
    body["checkpoint"] = {"path": path, "sha256": "0" * 64}
    with pytest.raises(bench.BenchError, match="not part of a \\$\\{NAME\\}"):
        bench.load_spec(dump_spec(tmp_path, body), expand=True)


def test_a_variable_value_bench_cannot_quote_is_refused(tmp_path, monkeypatch):
    """The expanded value is what a task's command line carries, so a variable
    with a single quote in its value is refused, like a quoted spec path."""
    monkeypatch.setenv("DATASET_DIR", "/datasets")
    monkeypatch.setenv("JEPA_ARTIFACTS", "/art'ifacts")
    spec = write_spec(tmp_path, **a_spec_naming_variables(tmp_path / "artifacts"))
    with pytest.raises(bench.BenchError, match="single quote"):
        bench.load_spec(spec, expand=True)


def test_an_hf_data_path_is_not_expanded(tmp_path, monkeypatch):
    """An hf:// path names a repo, not a file: it keeps whatever it says,
    variables and all."""
    monkeypatch.setenv("DATASET_DIR", "/datasets")
    body = spec_body(tmp_path)
    body["dataset"] = {"data_path": "hf://org/name", "revision": "v1"}
    spec = bench.load_spec(dump_spec(tmp_path, body), expand=True)
    assert spec.data_path == "hf://org/name@v1"
    assert spec.revision == "v1"
    assert "dataset.data_path" not in spec.expanded_from


def test_a_spec_rejects_malformed_expanded_from(tmp_path):
    body = spec_body(tmp_path)
    body["expanded_from"] = {"suite": "${A}"}
    with pytest.raises(bench.BenchError, match="names unknown field"):
        bench.load_spec(dump_spec(tmp_path, body))
    body["expanded_from"] = {"tasks.file": 7}
    with pytest.raises(bench.BenchError, match=r"expanded_from must map"):
        bench.load_spec(dump_spec(tmp_path, body))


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
    assert manifest["schema"] == 1
    assert manifest["suite"] == "pointmaze"
    assert manifest["spec_snapshot"] == str(root / "spec.yaml")
    assert manifest["spec_sha256"] == sha256_file(root / "spec.yaml")
    # the snapshot is a rewrite of the spec, not a copy of its bytes, and loads
    # back to the spec that was submitted
    assert bench.load_spec(root / "spec.yaml") == bench.load_spec(spec)
    assert manifest["spec"] == {
        "suite": "pointmaze",
        "entry": "projects/dummy/plan.py",
        "config": "plan_cem",
        "overrides": ["env=point_maze", "n_evals=50"],
        "data_path": "/data/point_maze",
        "revision": "v1",
        "task_file": "tasks/task_spec.npz",
        "task_sha256": sha256_file(checkout / "tasks/task_spec.npz"),
        "ckpt_path": "checkpoints/model.pt",
        "ckpt_sha256": sha256_file(checkout / "checkpoints/model.pt"),
        "eval_seeds": [100, 101, 102],
        "sbatch": ["--gres=gpu:1", "--time=4:00:00"],
        "expanded_from": {},
    }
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
            "--time=4:00:00",
            "--array=0-2",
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
    ckpt = str(checkout / "checkpoints/model.pt")
    task = str(checkout / "tasks/task_spec.npz")
    for seed, words in zip((100, 101, 102), parsed, strict=True):
        run_dir = root / f"seed{seed}"
        assert words == [
            "python",
            "-m",
            "jepa_agent.bench",
            "begin",
            "--run",
            str(run_dir),
            "&&",
            "python",
            "projects/dummy/plan.py",
            "--config-name=plan_cem",
            "env=point_maze",
            "n_evals=50",
            f"ckpt_path='{ckpt}'",  # quoted for hydra, then for the shell
            "task_source=file",
            f"task_spec_path='{task}'",
            "dataset.data_path='/data/point_maze'",
            f"seed={seed}",
            f"hydra.run.dir='{run_dir}'",
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "end",
            "--run",
            str(run_dir),
            "&&",
            "python",
            "-m",
            "jepa_agent.bench",
            "record",
            "--run",
            str(run_dir),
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
    run_dir = str(root / "seed100")
    words = shlex.split(line)
    assert run_dir in words
    assert f"hydra.run.dir='{run_dir}'" in words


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


def test_run_refuses_a_spec_outside_the_checkout_and_the_bench_root(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    moved = elsewhere / "spec.yaml"
    shutil.move(str(spec), moved)
    result = run_cli(
        "run", str(moved), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env, ok=False
    )
    assert "must live in the checkout or under the bench root" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()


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
        "--array=0-2",
        "scripts/slurm/run_array.sbatch",
    ]


def a_recording_submit(cluster) -> Path:
    """Wrap scripts/slurm/submit with a shim that logs its own arguments, one
    per line, then runs the real launcher it displaced."""
    checkout, _, _ = cluster
    real = checkout / "scripts/slurm/submit"
    moved = checkout / "scripts/slurm/submit.real"
    shutil.move(real, moved)
    log = checkout.parent / "submit.argv"
    real.write_text(
        "#!/bin/bash\n"
        f"printf '%s\\n' \"$@\" >> {shlex.quote(str(log))}\n"
        f'exec bash {shlex.quote(str(moved))} "$@"\n'
    )
    return log


@pytest.mark.parametrize(
    ("cap", "array", "recorded"),
    [([], "--array=0-2", None), (["--max-parallel", "4"], "--array=0-2%4", 4)],
)
def test_run_caps_the_array_concurrency(cluster, tmp_path, cap, array, recorded):
    """--max-parallel is a launch-time choice: it reaches submit's own flags
    and the manifest, never the spec's sbatch list; without it the array runs
    unthrottled."""
    checkout, env, _ = cluster
    argv = a_recording_submit(cluster)
    spec = write_spec(checkout)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), *cap, cwd=checkout, env=env
    )
    root = Path(result.stdout.strip().splitlines()[-1]).parent

    calls = [json.loads(line) for line in Path(env["SBATCH_LOG"]).read_text().splitlines()]
    assert array in calls[0]  # the cap reached the array option submit built
    assert json.loads((root / "manifest.json").read_text())["max_parallel"] == recorded
    assert argv.read_text().splitlines() == [  # the submit command line itself
        *cap,
        "--commands",
        str(root / "commands.txt"),
        "--output",
        f"{root}/slurm-%A_%a.out",
        "--parsable",
        "--gres=gpu:1",
        "--time=4:00:00",
    ]


@pytest.mark.parametrize("value", ["0", "-1"])
def test_run_refuses_a_max_parallel_that_is_not_positive(cluster, tmp_path, value):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    result = run_cli(
        "run",
        str(spec),
        "--bench-dir",
        str(tmp_path / "bench"),
        "--max-parallel",
        value,
        cwd=checkout,
        env=env,
        ok=False,
    )
    assert "--max-parallel must be positive" in result.stderr
    assert not Path(env["SBATCH_LOG"]).exists()  # nothing was submitted
    assert not (tmp_path / "bench").exists()  # and nothing was created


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


def a_two_id_sbatch(cluster, first_id, second_id):
    """A fake sbatch that prints a different job id per call: a stale venv makes
    submit queue a prep job before the array, so two ids reach stdout."""
    _, env, _ = cluster
    fake = Path(env["PATH"].split(":")[0]) / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, sys\n"
        "with open(os.environ['SBATCH_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "n = sum(1 for _ in open(os.environ['SBATCH_LOG']))\n"
        f"ids = {first_id}, {second_id}\n"
        "print(f'{ids[0] if n == 1 else ids[1]};cluster')\n"
    )
    fake.chmod(0o755)


def test_run_records_the_array_job_id_when_submit_prints_two(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    (checkout / ".venv/.jepa-sync-stamp").unlink()  # a stale venv: prep job first
    a_two_id_sbatch(cluster, 1001, 1002)
    result = run_cli("run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env)
    manifest = json.loads(Path(result.stdout.strip().splitlines()[-1]).read_text())
    calls = [json.loads(line) for line in Path(env["SBATCH_LOG"]).read_text().splitlines()]
    assert len(calls) == 2  # the prep job, then the array
    assert calls[1][-1] == "scripts/slurm/run_array.sbatch"
    assert manifest["job_ids"] == ["1002"]  # the array's id, not the prep job's


def test_run_writes_the_manifest_when_no_job_id_parses(cluster, tmp_path):
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    fake = Path(env["PATH"].split(":")[0]) / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, sys\n"
        "with open(os.environ['SBATCH_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print('submitted, somehow without an id')\n"
    )
    fake.chmod(0o755)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env, ok=False
    )
    assert result.returncode == 1
    assert Path(env["SBATCH_LOG"]).exists()  # the array was submitted
    manifests = list(tmp_path.rglob(bench.MANIFEST_NAME))
    assert len(manifests) == 1  # and its manifest was not lost
    manifest = json.loads(manifests[0].read_text())
    assert manifest["job_ids"]["unavailable"] == "no job id in submit's output"
    assert manifest["expected_seeds"] == [100, 101, 102]
    assert str(manifests[0]) in result.stderr


def test_run_writes_the_manifest_before_a_task_can_start(cluster, tmp_path):
    """A task the scheduler starts the moment the array exists must find the
    manifest its begin needs: this sbatch runs the first task line itself,
    before submit returns."""
    checkout, env, _ = cluster
    spec = write_spec(checkout, overrides=["n_evals=50"])  # the tiny config takes it
    a_tiny_entry(checkout)
    fake = Path(env["PATH"].split(":")[0]) / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import json, os, subprocess, sys\n"
        "with open(os.environ['SBATCH_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "line = open(os.environ['MANIFEST']).read().splitlines()[0]\n"
        "task = subprocess.run(['bash', '-c', line])\n"
        "print('12345;cluster')\n"
        "sys.exit(task.returncode)\n"
    )
    fake.chmod(0o755)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    record = json.loads((root / "seed100" / "record.json").read_text())
    assert record["seed"] == 100  # begin through record all ran, inside submit
    assert record["metrics"] == {"final_eval/success_rate": 0.0, "final_eval/mean_dist": 1.5}
    assert json.loads((root / "manifest.json").read_text())["job_ids"] == ["12345"]


def test_run_submits_with_the_resolved_bench_root_as_bench_dir(cluster, tmp_path):
    """The launcher binds $BENCH_DIR into the container, so submit must receive
    the resolved root the runs use — the --bench-dir value or the $SCRATCH
    fallback — not whatever env.sh set or left unset."""
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    record = tmp_path / "bench_dirs.log"
    fake = Path(env["PATH"].split(":")[0]) / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import os\n"
        f"with open({str(record)!r}, 'a') as f:\n"
        "    f.write(os.environ.get('BENCH_DIR', '') + '\\n')\n"
        "print('12345;cluster')\n"
    )
    fake.chmod(0o755)

    bench_dir = tmp_path / "bench"
    run_cli("run", str(spec), "--bench-dir", str(bench_dir), cwd=checkout, env=env)

    fallback = dict(env)
    fallback.pop("BENCH_DIR", None)
    fallback.pop("SCRATCH", None)
    fallback["SCRATCH"] = str(tmp_path / "scratch")
    run_cli("run", str(spec), cwd=checkout, env=fallback)

    assert record.read_text().splitlines() == [
        str(bench_dir.resolve()),
        str((tmp_path / "scratch" / "jepa-bench").resolve()),
    ]


def test_run_records_a_failed_submission_in_the_manifest(cluster, tmp_path):
    """The manifest is written before submit runs, so a submit that fails must
    not leave it claiming the ids are still pending."""
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    fake = Path(env["PATH"].split(":")[0]) / "sbatch"
    fake.write_text(
        f"#!{shutil.which('python3')}\n"
        "import sys\n"
        "sys.stderr.write('sbatch: invalid partition\\n')\n"
        "sys.exit(1)\n"
    )
    fake.chmod(0o755)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env, ok=False
    )
    assert "submit failed (1)" in result.stderr
    manifests = list(tmp_path.rglob(bench.MANIFEST_NAME))
    assert len(manifests) == 1  # the manifest exists, and tells what happened
    manifest = json.loads(manifests[0].read_text())
    assert manifest["job_ids"]["unavailable"] == "submit failed (1): no array was submitted"


#: the bytes a model snapshot's ``model.safetensors`` holds, and their digest —
#: what the Hub's file metadata reports for it and a spec's checkpoint.sha256 pins
_MODEL_WEIGHTS = b"weights"
_MODEL_WEIGHTS_SHA = hashlib.sha256(_MODEL_WEIGHTS).hexdigest()


def a_hub(
    monkeypatch,
    dataset_sha: str = "b" * 40,
    model_sha: str = "c" * 40,
    weights_sha: str = _MODEL_WEIGHTS_SHA,
    error: Exception | None = None,
) -> list[tuple]:
    """The Hub as ``run_suite`` asks it: ``dataset_info`` and ``model_info``
    each answer their own commit (distinct, so a repo-type swap cannot pass
    unnoticed), or one error, and every call records the repo type and
    revision it asked about. A ``model_info`` asked for file metadata — the
    file list at the pinned commit — answers the LFS sha256 of
    ``model.safetensors``, by default the digest of the bytes
    ``a_model_snapshot`` writes."""
    import huggingface_hub

    calls = []

    class Api:
        def auth_check(self, repo_id, *, repo_type=None):
            pass

        def dataset_info(self, repo_id, *, revision=None):
            calls.append(("dataset", repo_id, revision))
            if error is not None:
                raise error
            return SimpleNamespace(sha=dataset_sha)

        def model_info(self, repo_id, *, revision=None, files_metadata=False):
            calls.append(("model", repo_id, revision))
            if error is not None:
                raise error
            if files_metadata:
                return SimpleNamespace(
                    sha=model_sha,
                    siblings=[
                        SimpleNamespace(
                            rfilename=WEIGHTS_FILE, lfs=SimpleNamespace(sha256=weights_sha)
                        )
                    ],
                )
            return SimpleNamespace(sha=model_sha)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return calls


def run_suite_here(cluster, monkeypatch, spec: Path, bench_dir: Path) -> Path:
    """``bench run`` in this process, from the checkout on the cluster fixture's
    login node — where the Hub the revision is resolved against can be mocked
    (``run_cli`` runs a subprocess no monkeypatch reaches)."""
    checkout, env, _ = cluster
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(os, "environ", env)
    return bench.run_suite(spec, bench_dir=bench_dir)


@pytest.mark.parametrize(
    ("revision", "asked", "recorded_revision"),
    [
        ("v1", [("dataset", "org/name", "v1")], "v1"),  # the pinned tag
        (None, [("dataset", "org/name", None)], {"unavailable": "not pinned in the spec"}),
        # a file digest's 64 hex characters are not a commit id: a revision to ask of the Hub
        ("a" * 64, [("dataset", "org/name", "a" * 64)], "a" * 64),
    ],
)
def test_run_resolves_the_dataset_revision_to_a_commit_at_submit(
    cluster, tmp_path, monkeypatch, revision, asked, recorded_revision
):
    """What the runs use is fixed at submit: an ``hf://`` revision — or the
    repo's default branch, when the spec pins none — is resolved once, on the
    login node, and every seed's command line and the manifest carry the
    commit, so a revision that moves later changes nothing a run depends on."""
    checkout, _, _ = cluster
    spec = write_spec(checkout, dataset={"data_path": "hf://org/name", "revision": revision})
    calls = a_hub(monkeypatch, "b" * 40)
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert calls == asked  # resolved once, not once per seed
    root = manifest_path.parent
    for line in (root / "commands.txt").read_text().splitlines():
        assert f"dataset.data_path='hf://org/name@{'b' * 40}'" in shlex.split(line)
    assert json.loads(manifest_path.read_text())["dataset"] == {
        "revision": recorded_revision,
        "commit": "b" * 40,
    }


def test_run_takes_a_commit_id_revision_as_the_commit_without_asking_the_hub(
    cluster, tmp_path, monkeypatch
):
    """A revision that already is a commit id is immutable: submit takes it as
    the resolved commit with no Hub call, so a commit-pinned spec still submits
    offline."""
    checkout, _, _ = cluster
    spec = write_spec(checkout, dataset={"data_path": "hf://org/name", "revision": "a" * 40})
    calls = a_hub(monkeypatch, error=OSError("offline"))  # any call would fail the run
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert calls == []
    root = manifest_path.parent
    line = (root / "commands.txt").read_text().splitlines()[0]
    assert f"dataset.data_path='hf://org/name@{'a' * 40}'" in shlex.split(line)
    assert json.loads(manifest_path.read_text())["dataset"] == {
        "revision": "a" * 40,
        "commit": "a" * 40,
    }

    run_dir = run_task(checkout, root / "seed100", seed=100, final={"success_rate": 0.42})
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env())
    record = json.loads((run_dir / "record.json").read_text())
    assert record["provenance"]["dataset"] == {"revision": "a" * 40, "commit": "a" * 40}


def test_run_carries_local_data_without_a_hub_call(cluster, tmp_path, monkeypatch):
    """A local data path is carried as it is: no Hub call, and its revision is
    recorded unverified."""
    checkout, _, _ = cluster
    spec = write_spec(checkout)  # /data/point_maze, revision v1
    calls = a_hub(monkeypatch, error=OSError("offline"))  # any call would fail the run
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert calls == []
    root = manifest_path.parent
    for line in (root / "commands.txt").read_text().splitlines():
        assert "dataset.data_path='/data/point_maze'" in shlex.split(line)
    assert json.loads(manifest_path.read_text())["dataset"] == {
        "revision": "v1",
        "commit": {"unavailable": "local data path: the revision is not verified"},
    }


@pytest.mark.parametrize(
    ("dataset_sha", "error", "fragment"),
    [
        ("b" * 40, OSError("offline"), "cannot resolve the dataset revision"),
        ("a" * 64, None, "not a commit id"),
    ],
)
def test_run_refuses_when_the_revision_does_not_resolve(
    cluster, tmp_path, monkeypatch, dataset_sha, error, fragment
):
    """The revision is resolved before anything runs: a Hub that cannot be
    asked, or answers with something that is not a commit id, refuses the run
    before anything is submitted or created."""
    checkout, env, _ = cluster
    spec = write_spec(checkout, dataset={"data_path": "hf://org/name", "revision": "v1"})
    a_hub(monkeypatch, dataset_sha=dataset_sha, error=error)
    with pytest.raises(bench.BenchError, match=fragment):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert not Path(env["SBATCH_LOG"]).exists()  # nothing was submitted
    assert not (tmp_path / "bench").exists()  # and nothing was created


# -- an hf:// checkpoint --------------------------------------------------------------


MODEL_REPO = "org/jepa-agent-pointmaze-dino-base"
MODEL_COMMIT = "c" * 40


def a_model_snapshot(monkeypatch, tmp_path, commit: str = MODEL_COMMIT) -> SimpleNamespace:
    """A model repo's snapshot, as the tasks see it: the ``model.safetensors``
    a spec can pin. snapshot_download answers only that repo, as a model, at
    the pinned commit, and records what it was asked for."""
    import huggingface_hub

    snap = tmp_path / "hub" / "models--org--jepa-agent-pointmaze-dino-base" / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / WEIGHTS_FILE).write_bytes(_MODEL_WEIGHTS)
    calls = []

    def snapshot_download(repo_id, *, repo_type, revision):
        assert repo_type == "model", "a model repo must be downloaded as one"
        assert repo_id == MODEL_REPO, f"downloaded {repo_id}, not the pinned model repo"
        assert revision == commit, f"downloaded revision {revision!r}, not the pinned commit"
        calls.append((repo_id, repo_type, revision))
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return SimpleNamespace(snap=snap, calls=calls)


def an_hf_checkpoint(snap: Path) -> dict:
    """The checkpoint section of a spec pinning the snapshot's weights."""
    return {"path": f"hf://{MODEL_REPO}", "sha256": sha256_file(snap / WEIGHTS_FILE)}


def test_run_pins_an_hf_checkpoint_to_its_commit_and_verifies_model_safetensors(
    cluster, tmp_path, monkeypatch
):
    """What a run loads is fixed at submit: an ``hf://`` checkpoint names a model
    repo, whose revision is resolved once — to its immutable commit, never a
    movable tag — whose ``model.safetensors`` (the file the spec's sha256
    names) is checked against the digest the Hub records for it at that
    commit, with nothing downloaded, and whose repo and commit every task's
    command line pins and the manifest, provenance and record carry."""
    checkout, _, _ = cluster
    calls = a_hub(monkeypatch)  # the model repo's commit, distinct from any dataset's
    hub_repo = a_model_snapshot(monkeypatch, tmp_path)
    spec = write_spec(checkout, checkpoint=an_hf_checkpoint(hub_repo.snap))
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert calls == [
        ("model", MODEL_REPO, None),  # the model revision, resolved once
        ("model", MODEL_REPO, MODEL_COMMIT),  # the weights digest, at that commit
    ]
    assert hub_repo.calls == []  # the pin was checked without a download
    root = manifest_path.parent
    pinned = f"hf://{MODEL_REPO}@{MODEL_COMMIT}"
    for line in (root / "commands.txt").read_text().splitlines():
        assert f"ckpt_path='{pinned}'" in shlex.split(line)
    assert json.loads(manifest_path.read_text())["model"] == {
        "repo": MODEL_REPO,
        "commit": MODEL_COMMIT,
    }

    # the task chain runs in this process, against the mocked Hub
    run_dir = root / "seed100"
    bench.begin(run_dir)
    assert hub_repo.calls == [(MODEL_REPO, "model", MODEL_COMMIT)]  # the task's download
    a_run(run_dir, seed=100, final={"success_rate": 0.42})
    bench.end(run_dir)
    bench.write_record(run_dir)
    record = json.loads((run_dir / "record.json").read_text())
    assert record["provenance"]["model"] == {"repo": MODEL_REPO, "commit": MODEL_COMMIT}
    assert record["provenance"]["checkpoint_sha256"] == sha256_file(hub_repo.snap / WEIGHTS_FILE)


def test_an_hf_checkpoint_may_name_a_folder_of_a_repo(cluster, tmp_path, monkeypatch):
    """A repo that holds several models keeps each in a folder: the digest is
    asked for that folder's weights, the folder stays in what every task
    loads and in the manifest, and a task downloads that folder only."""
    import huggingface_hub

    checkout, _, _ = cluster
    a_hub(monkeypatch)
    snap = tmp_path / "hub" / "snapshots" / MODEL_COMMIT
    (snap / "umaze" / "sg").mkdir(parents=True)
    (snap / "umaze" / "sg" / WEIGHTS_FILE).write_bytes(_MODEL_WEIGHTS)
    digest = sha256_file(snap / "umaze" / "sg" / WEIGHTS_FILE)
    asked, downloads = [], []

    def lfs_sha256(rid, revision, filename):
        asked.append(filename)
        return digest

    def snapshot_download(repo_id, *, repo_type, revision, allow_patterns):
        downloads.append((repo_id, revision, allow_patterns))
        return str(snap)

    monkeypatch.setattr(bench, "lfs_sha256", lfs_sha256)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    pinned = f"hf://{MODEL_REPO}@{MODEL_COMMIT}/umaze/sg"
    spec = write_spec(checkout, checkpoint={"path": pinned, "sha256": digest})
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert asked == [f"umaze/sg/{WEIGHTS_FILE}"]
    for line in (manifest_path.parent / "commands.txt").read_text().splitlines():
        assert f"ckpt_path='{pinned}'" in shlex.split(line)
    assert json.loads(manifest_path.read_text())["model"] == {
        "repo": MODEL_REPO,
        "commit": MODEL_COMMIT,
        "path": "umaze/sg",
    }
    bench.begin(manifest_path.parent / "seed100")
    assert downloads == [(MODEL_REPO, MODEL_COMMIT, ["umaze/sg/*"])]


def test_run_refuses_an_hf_checkpoint_that_fails_its_pin(cluster, tmp_path, monkeypatch):
    """The model's ``model.safetensors`` is digest-checked against the sha256
    the Hub records before anything is submitted or created, like a local
    checkpoint file — with nothing downloaded."""
    checkout, env, _ = cluster
    a_hub(monkeypatch)  # the Hub records the digest of the snapshot's weights
    hub_repo = a_model_snapshot(monkeypatch, tmp_path)
    spec = write_spec(checkout, checkpoint={"path": f"hf://{MODEL_REPO}", "sha256": "0" * 64})
    with pytest.raises(bench.BenchError, match=f"{WEIGHTS_FILE} sha256"):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert hub_repo.calls == []  # the refusal came without a download
    assert not Path(env["SBATCH_LOG"]).exists()
    assert not (tmp_path / "bench").exists()


@pytest.mark.parametrize(
    ("siblings", "fragment"),
    [
        pytest.param([], "holds no model.safetensors", id="no-weights-file"),
        pytest.param(
            [SimpleNamespace(rfilename=WEIGHTS_FILE, lfs=None)],
            "not LFS-tracked",
            id="not-lfs-tracked",
        ),
    ],
)
def test_run_refuses_an_hf_checkpoint_the_hub_names_no_digest_for(
    cluster, tmp_path, monkeypatch, siblings, fragment
):
    """The pin compares against the sha256 the Hub records for
    ``model.safetensors`` as an LFS file at the pinned commit: a repo that
    holds no such file, or holds it outside LFS, records no digest to compare
    against, so the run is refused before anything is submitted — or
    downloaded."""
    import huggingface_hub

    class Api:
        def auth_check(self, repo_id, *, repo_type=None):
            pass

        def model_info(self, repo_id, *, revision=None, files_metadata=False):
            if not files_metadata:
                return SimpleNamespace(sha=MODEL_COMMIT)
            return SimpleNamespace(sha=MODEL_COMMIT, siblings=siblings)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    hub_repo = a_model_snapshot(monkeypatch, tmp_path)
    checkout, env, _ = cluster
    spec = write_spec(checkout, checkpoint=an_hf_checkpoint(hub_repo.snap))
    with pytest.raises(bench.BenchError, match=fragment):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert hub_repo.calls == []  # the refusal came without a download
    assert not Path(env["SBATCH_LOG"]).exists()
    assert not (tmp_path / "bench").exists()


def test_run_refuses_an_hf_checkpoint_this_user_cannot_download(cluster, tmp_path, monkeypatch):
    """A gated repo shows its file metadata, digest included, to anyone, so a
    matching digest is not enough: the run is refused when the Hub says this
    user cannot download from the repo, before anything is submitted."""
    import huggingface_hub

    class Api:
        def auth_check(self, repo_id, *, repo_type=None):
            raise PermissionError(f"{repo_id} is gated")

        def model_info(self, repo_id, *, revision=None, files_metadata=False):
            return SimpleNamespace(
                sha=MODEL_COMMIT,
                siblings=[
                    SimpleNamespace(
                        rfilename=WEIGHTS_FILE, lfs=SimpleNamespace(sha256=_MODEL_WEIGHTS_SHA)
                    )
                ],
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    hub_repo = a_model_snapshot(monkeypatch, tmp_path)
    checkout, env, _ = cluster
    spec = write_spec(checkout, checkpoint=an_hf_checkpoint(hub_repo.snap))
    with pytest.raises(bench.BenchError, match="is gated"):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert hub_repo.calls == []
    assert not Path(env["SBATCH_LOG"]).exists()


@pytest.mark.parametrize(
    ("error", "fragment"),
    [
        (OSError("offline"), "cannot resolve the model revision"),
        (None, "not a commit id"),  # the Hub answers with a file digest
    ],
)
def test_run_refuses_when_the_model_revision_does_not_resolve(
    cluster, tmp_path, monkeypatch, error, fragment
):
    checkout, env, _ = cluster
    calls = a_hub(monkeypatch, model_sha="a" * 64, error=error)
    spec = write_spec(checkout, checkpoint={"path": f"hf://{MODEL_REPO}", "sha256": "0" * 64})
    with pytest.raises(bench.BenchError, match=fragment):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert calls == [("model", MODEL_REPO, None)]
    assert not Path(env["SBATCH_LOG"]).exists()


def test_begin_re_verifies_the_pinned_model_where_the_task_runs(cluster, tmp_path, monkeypatch):
    """A queue can outlive a pinned model's cache: begin re-resolves the commit
    the manifest pinned and re-checks the digest, so a corrupt snapshot fails
    the task before its entry starts — and a manifest that names no model
    cannot be run against an ``hf://`` spec."""
    checkout, _, _ = cluster
    a_hub(monkeypatch)
    hub_repo = a_model_snapshot(monkeypatch, tmp_path)
    spec = write_spec(checkout, checkpoint=an_hf_checkpoint(hub_repo.snap))
    root = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench").parent
    (hub_repo.snap / WEIGHTS_FILE).write_bytes(b"tampered in the cache")
    with pytest.raises(bench.BenchError, match=f"{WEIGHTS_FILE} sha256"):
        bench.begin(root / "seed100")
    assert not (root / "seed100" / "provenance.json").exists()

    (hub_repo.snap / WEIGHTS_FILE).write_bytes(_MODEL_WEIGHTS)
    manifest = json.loads((root / "manifest.json").read_text())
    del manifest["model"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(bench.BenchError, match="records no model"):
        bench.begin(root / "seed100")


def test_a_local_checkpoint_records_no_model(cluster, tmp_path):
    """A local checkpoint carries no repo: the manifest and the record say so,
    rather than naming something they cannot know."""
    checkout, env, _ = cluster
    spec = write_spec(checkout)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    assert json.loads((root / "manifest.json").read_text())["model"] is None
    run_dir = root / "seed100"
    run_cli("begin", "--run", str(run_dir), cwd=checkout, env=record_env())
    a_run(run_dir, seed=100, final={"success_rate": 0.42})
    run_cli("end", "--run", str(run_dir), cwd=checkout, env=record_env())
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env())
    assert json.loads((run_dir / "record.json").read_text())["provenance"]["model"] is None


# -- a task: begin and end ----------------------------------------------------------


def a_submitted_suite(cluster, tmp_path, *, spec_changes=None):
    """A run root as `bench run` leaves it (fake Slurm): the manifest, the spec
    snapshot, and one run directory per seed, ready for a task."""
    checkout, env, _ = cluster
    spec = write_spec(checkout, **(spec_changes or {}))
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path / "bench"), cwd=checkout, env=env
    )
    return checkout, Path(result.stdout.strip().splitlines()[-1]).parent


def a_run(run_dir: Path, *, seed: int = 100, final: dict | None = None):
    """The entry's artifacts in the run directory: the config hydra resolved
    and the metrics logs it wrote."""
    (run_dir / ".hydra").mkdir(parents=True)
    (run_dir / ".hydra/config.yaml").write_text(f"seed: {seed}\ngoal_H: 25\n")
    entries = [{"step": 1, "mpc/success_rate": 0.1}]
    if final is not None:
        entries.append({f"final_eval/{name}": value for name, value in final.items()})
    (run_dir / "logs.json").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return run_dir


def run_task(
    checkout: Path, run_dir: Path, *, seed: int = 100, final: dict | None = None, env=None
):
    """Drive one task's chain by hand: begin, the entry's artifacts, end."""
    env = record_env() if env is None else env
    run_cli("begin", "--run", str(run_dir), cwd=checkout, env=env)
    a_run(run_dir, seed=seed, final=final)
    run_cli("end", "--run", str(run_dir), cwd=checkout, env=env)
    return run_dir


def test_begin_verifies_the_pins_again_where_the_task_runs(cluster, tmp_path):
    """The queue can outlive a pinned file: whatever changed since submit fails
    the task before its entry starts, so nothing records against it."""
    checkout, root = a_submitted_suite(cluster, tmp_path)
    (checkout / "checkpoints/model.pt").write_bytes(b"retrained")
    result = run_cli(
        "begin", "--run", str(root / "seed100"), cwd=checkout, env=record_env(), ok=False
    )
    assert "fails its pin" in result.stderr and "checkpoint" in result.stderr
    assert not (root / "seed100" / "provenance.json").exists()

    (checkout / "checkpoints/model.pt").unlink()
    result = run_cli(
        "begin", "--run", str(root / "seed100"), cwd=checkout, env=record_env(), ok=False
    )
    assert "does not exist" in result.stderr


def test_begin_stamps_the_execution_provenance(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    image = "registry.example/team/base@sha256:" + "a" * 64
    env = record_env(JEPA_IMAGE=image, SIF="/scratch/image.sif")
    result = run_cli("begin", "--run", str(root / "seed100"), cwd=checkout, env=env)
    assert result.stdout.strip() == str(root / "seed100" / "provenance.json")
    provenance = json.loads((root / "seed100" / "provenance.json").read_text())
    assert provenance["schema"] == 1
    assert provenance["seed"] == 100
    assert provenance["task_sha256"] == sha256_file(checkout / "tasks/task_spec.npz")
    assert provenance["checkpoint_sha256"] == sha256_file(checkout / "checkpoints/model.pt")
    assert provenance["uv_lock_sha256"] == sha256_file(checkout / "uv.lock")
    assert provenance["image"] == {"ref": image, "sif": "/scratch/image.sif"}
    assert provenance["commit"]["sha"]["unavailable"]  # the fixture checkout is no git repo
    assert provenance["start"] > 0
    assert "end" not in provenance  # the entry has not run yet


def test_end_stamps_the_time_and_the_pinned_dataset(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = root / "seed100"
    result = run_cli("end", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert bench.PROVENANCE_NAME in result.stderr  # no begin: no provenance file

    run_cli("begin", "--run", str(run_dir), cwd=checkout, env=record_env())
    started = json.loads((run_dir / "provenance.json").read_text())["start"]
    run_cli("end", "--run", str(run_dir), cwd=checkout, env=record_env())
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert provenance["end"] >= started
    assert provenance["dataset"] == {  # the spec's dataset, as the manifest pinned it
        "revision": "v1",
        "commit": {"unavailable": "local data path: the revision is not verified"},
    }


# -- recording a run ----------------------------------------------------------------


def test_record_writes_the_full_record(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    git = ["git", "-C", str(checkout)]
    identity = ["-c", "user.email=b@bench", "-c", "user.name=bench"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, *identity, "add", "-A"], check=True)
    subprocess.run([*git, *identity, "commit", "-q", "-m", "bench"], check=True)
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, text=True, capture_output=True
    ).stdout.strip()
    image = "registry.example/team/base@sha256:" + "a" * 64
    env = record_env(JEPA_IMAGE=image, SIF="/scratch/image.sif")
    run_dir = run_task(
        checkout,
        root / "seed100",
        seed=100,
        final={"success_rate": 0.42, "mean_dist": 0.5},
        env=env,
    )
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=env)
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
    assert provenance["uv_lock_sha256"] == sha256_file(checkout / "uv.lock")
    assert provenance["image"] == {"ref": image, "sif": "/scratch/image.sif"}
    assert provenance["commit"] == {"sha": sha, "dirty": False, "best_effort": True}
    assert provenance["dataset"]["revision"] == "v1"
    assert (
        provenance["dataset"]["commit"]["unavailable"]
        == "local data path: the revision is not verified"
    )
    assert provenance["eval_seed"] == 100
    assert 0 <= provenance["wall_time_s"] < 60
    assert not [p for p in run_dir.iterdir() if p.name.startswith("record.json.")]  # no temp left


def test_record_marks_undeterminable_fields_unavailable(cluster, tmp_path):
    checkout, root = a_submitted_suite(
        cluster,
        tmp_path,
        spec_changes={"dataset": {"data_path": "/data/point_maze", "revision": None}},
    )
    (checkout / "uv.lock").unlink()
    env = record_env()  # no SIF, no JEPA_IMAGE, and the checkout is no git repo
    run_dir = run_task(checkout, root / "seed100", seed=100, final={"success_rate": 0.42}, env=env)
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=env)
    provenance = json.loads((run_dir / "record.json").read_text())["provenance"]
    assert provenance["uv_lock_sha256"]["unavailable"] == f"no {checkout / 'uv.lock'}"
    assert provenance["image"]["ref"]["unavailable"]
    assert provenance["image"]["sif"]["unavailable"] == "SIF is not set"
    assert provenance["commit"]["sha"]["unavailable"]
    assert provenance["commit"]["dirty"]["unavailable"]
    assert provenance["commit"]["best_effort"] is True  # the marker stays either way
    assert provenance["dataset"]["revision"]["unavailable"] == "not pinned in the spec"
    assert provenance["dataset"]["commit"]["unavailable"]


def test_record_refuses_a_run_without_final_metrics(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = run_task(checkout, root / "seed100", final=None)
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "no final_eval" in result.stderr
    assert not (run_dir / "record.json").exists()

    (run_dir / "logs.json").write_text("not json\n")
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "malformed line" in result.stderr

    (run_dir / "logs.json").unlink()
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "did not run" in result.stderr


def test_record_refuses_a_run_directory_whose_seed_differs(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = run_task(checkout, root / "seed100", seed=101, final={"success_rate": 0.42})
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "ran with seed 101, not 100" in result.stderr
    assert not (run_dir / "record.json").exists()


def test_record_refuses_a_seed_it_cannot_verify(cluster, tmp_path):
    """The seed a record claims is the one the resolved config says it ran
    with — a string, a missing seed or an unreadable config will not do."""
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = run_task(checkout, root / "seed100", final={"success_rate": 0.42})
    for config in ("seed: '100'\n", "goal_H: 25\n"):
        (run_dir / ".hydra/config.yaml").write_text(config)
        result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
        assert "no integer seed" in result.stderr
        assert not (run_dir / "record.json").exists()
    (run_dir / ".hydra/config.yaml").write_text("seed: [broken\n")
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "no resolved config" in result.stderr


def test_record_refuses_a_run_that_did_not_run_through_bench(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = root / "seed100"
    a_run(run_dir, seed=100, final={"success_rate": 0.42})
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert bench.PROVENANCE_NAME in result.stderr  # no provenance: no begin

    run_cli("begin", "--run", str(run_dir), cwd=checkout, env=record_env())  # but no end
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "no start and end time" in result.stderr

    result = run_cli("record", "--run", str(tmp_path), cwd=checkout, env=record_env(), ok=False)
    assert "not a bench run directory" in result.stderr


def test_record_reads_the_snapshot_not_the_submitted_spec(cluster, tmp_path):
    """Editing or deleting the spec after submitting cannot change what a run
    is judged against: record reads the run root's digest-checked copy."""
    checkout, root = a_submitted_suite(cluster, tmp_path)
    spec = checkout / "spec.yaml"
    run_dir = run_task(checkout, root / "seed100", final={"success_rate": 0.42})
    spec.write_text("suite: tampered\n")  # the original is mutable; the snapshot is not
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env())
    assert json.loads((run_dir / "record.json").read_text())["suite"] == "pointmaze"

    spec.unlink()
    again = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env()).stdout
    assert again.strip() == str(run_dir / "record.json")


def test_record_refuses_an_edited_spec_snapshot(cluster, tmp_path):
    checkout, root = a_submitted_suite(cluster, tmp_path)
    run_dir = run_task(checkout, root / "seed100", final={"success_rate": 0.42})
    (root / "spec.yaml").write_text("suite: tampered\n")  # between end and record
    result = run_cli("record", "--run", str(run_dir), cwd=checkout, env=record_env(), ok=False)
    assert "fails its pin" in result.stderr
    assert not (run_dir / "record.json").exists()


def test_record_names_the_commit_resolved_at_submit(cluster, tmp_path, monkeypatch):
    """What a record names is fixed at submit: end and record read the manifest,
    so a tag that moves while the run evaluates — in the shared Hub cache
    another job's download left, or on the Hub itself — cannot change it."""
    checkout, _, _ = cluster
    spec = write_spec(checkout, dataset={"data_path": "hf://org/name", "revision": "v1"})
    a_hub(monkeypatch, dataset_sha="b" * 40)  # what the tag named at submit
    root = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench").parent
    # the tag moves after submit: in the shared cache's ref, and on the Hub
    refs = tmp_path / "moved" / "hub" / "datasets--org--name" / "refs"
    refs.mkdir(parents=True)
    refs.joinpath("v1").write_text("c" * 40 + "\n")
    a_hub(monkeypatch, dataset_sha="c" * 40)
    task_env = record_env(HF_HOME=str(tmp_path / "moved"))
    run_dir = run_task(
        checkout, root / "seed100", seed=100, final={"success_rate": 0.42}, env=task_env
    )
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=task_env)
    record = json.loads((run_dir / "record.json").read_text())
    assert record["provenance"]["dataset"] == {"revision": "v1", "commit": "b" * 40}

    # and re-recording reproduces it, whatever the tag says now
    before = (run_dir / "record.json").read_text()
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=task_env)
    assert (run_dir / "record.json").read_text() == before


# -- the table ----------------------------------------------------------------------


def write_manifest(root: Path, seeds: list[int], *, runs: list[dict] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": bench.SCHEMA,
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


def write_record(
    run_dir: Path,
    metrics: dict,
    *,
    seed: int = 100,
    suite: str = "pointmaze",
    schema=bench.SCHEMA,
    checkpoint_sha256: str = "0" * 64,
    model: dict | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "record.json"
    path.write_text(
        json.dumps(
            {
                "schema": schema,
                "suite": suite,
                "seed": seed,
                "metrics": {f"final_eval/{name}": value for name, value in metrics.items()},
                "provenance": {"checkpoint_sha256": checkpoint_sha256, "model": model},
            }
        )
        + "\n"
    )
    return path


def test_table_names_the_checkpoint_its_records_share(tmp_path):
    """A table's numbers are bound to the checkpoint its records loaded: the
    row echoes the identity they share — the sha256 the tasks verified, and
    the model repo and commit when the checkpoint was an ``hf://`` one — so a
    card quoting the table can be checked against the weights."""
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    sha = "d" * 64
    for seed in (100, 101):
        write_record(root / f"seed{seed}", {"success_rate": 0.4}, seed=seed, checkpoint_sha256=sha)
    row = bench.build_table(manifest)
    assert row["checkpoint"] == {"sha256": sha}
    model = {"repo": MODEL_REPO, "commit": "e" * 40}
    write_record(
        root / "seed100", {"success_rate": 0.4}, seed=100, checkpoint_sha256=sha, model=model
    )
    write_record(
        root / "seed101", {"success_rate": 0.6}, seed=101, checkpoint_sha256=sha, model=model
    )
    row = bench.build_table(manifest)
    assert row["checkpoint"] == {"sha256": sha, "model": model}
    as_json = run_cli("table", str(manifest), "--format", "json", cwd=tmp_path).stdout
    assert json.loads(as_json)["checkpoint"] == {"sha256": sha, "model": model}


def test_table_refuses_records_that_do_not_share_one_checkpoint(tmp_path):
    """Records over two checkpoints are not one suite's numbers: no single
    table can stand for them, so the table is refused."""
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100, checkpoint_sha256="a" * 64)
    write_record(root / "seed101", {"success_rate": 0.6}, seed=101, checkpoint_sha256="b" * 64)
    with pytest.raises(bench.BenchError, match="more than one checkpoint"):
        bench.build_table(manifest)
    # the model block is part of the identity: the same sha256 reached
    # through a second repo is still two identities
    write_record(
        root / "seed101",
        {"success_rate": 0.6},
        seed=101,
        checkpoint_sha256="a" * 64,
        model={"repo": "org/jepa-agent-other", "commit": "e" * 40},
    )
    with pytest.raises(bench.BenchError, match="more than one checkpoint"):
        bench.build_table(manifest)


def test_table_refuses_a_record_that_states_no_checkpoint(tmp_path):
    """A record without the checkpoint its task verified is not a record
    bench wrote; the table cannot bind it to anything."""
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    run_dir = root / "seed100"
    run_dir.mkdir(parents=True)
    (run_dir / "record.json").write_text(
        json.dumps({"schema": bench.SCHEMA, "suite": "pointmaze", "seed": 100, "metrics": {}})
        + "\n"
    )
    with pytest.raises(bench.BenchError, match="states no checkpoint sha256"):
        bench.build_table(manifest)


def test_table_means_and_sample_sd(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101, 102])
    for seed, value in zip((100, 101, 102), (0.4, 0.5, 0.6), strict=True):
        write_record(root / f"seed{seed}", {"success_rate": value}, seed=seed)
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
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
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
        {"seed": 103, "dir": str(root / "seed103")},
        {"seed": 103, "dir": str(root / "seed103-alt")},  # listed twice: duplicate
        {"seed": 104, "dir": str(root / "seed104")},
    ]
    manifest = write_manifest(root, [100, 101, 102, 103, 104], runs=runs)
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    write_record(root / "seed102", {"success_rate": float("nan")}, seed=102)  # non-finite
    write_record(root / "seed103", {"success_rate": 0.99}, seed=103)  # a duplicate: never averaged
    write_record(root / "seed103-alt", {"success_rate": 0.99}, seed=103)
    write_record(root / "seed104", {"success_rate": 0.6}, seed=104)
    row = bench.build_table(manifest)
    # 102 recorded a run, just not a finite value for this metric
    assert row["seeds"]["recorded"] == [100, 102, 104]
    assert row["seeds"]["missing"] == [101]
    assert row["seeds"]["duplicate"] == [103]
    assert row["non_finite"] == {"final_eval/success_rate": [102]}
    entry = row["metrics"]["final_eval/success_rate"]
    assert entry["mean"] == pytest.approx(0.5) and entry["n"] == 2


def test_table_skips_a_record_that_lacks_a_metric(tmp_path):
    """A record without a metric contributes to neither its mean nor its
    non-finite list; its seed is reported as that metric's gap."""
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    write_record(root / "seed100", {"success_rate": 0.4, "mean_dist": 0.5}, seed=100)
    write_record(root / "seed101", {"success_rate": 0.6}, seed=101)  # no mean_dist
    row = bench.build_table(manifest)
    assert row["metrics"]["final_eval/success_rate"]["n"] == 2
    assert row["metrics"]["final_eval/mean_dist"] == {
        "mean": 0.5,
        "sd": None,
        "n": 1,
        "values": [{"seed": 100, "value": 0.5}],
        "delta": None,
        "regression": None,
    }
    assert row["non_finite"]["final_eval/mean_dist"] == []
    assert row["metric_gaps"] == {
        "final_eval/success_rate": [],
        "final_eval/mean_dist": [101],
    }
    md = run_cli("table", str(manifest), cwd=tmp_path).stdout
    assert "- metric gaps (not averaged): final_eval/mean_dist: seeds 101" in md
    assert "final_eval/mean_dist:101" in bench.render_csv(row).splitlines()[1]


def test_table_counts_an_expected_seed_the_manifest_does_not_run_as_missing(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101], runs=[{"seed": 100, "dir": str(root / "seed100")}])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    row = bench.build_table(manifest)
    assert row["seeds"] == {
        "expected": [100, 101],
        "recorded": [100],
        "missing": [101],  # not dropped from the denominator
        "duplicate": [],
    }


def test_table_refuses_a_record_that_is_not_its_run(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    run = root / "seed100"
    write_record(run, {"success_rate": 0.4}, seed=100, suite="other")
    with pytest.raises(bench.BenchError, match="suite"):
        bench.build_table(manifest)
    write_record(run, {"success_rate": 0.4}, seed=101)
    with pytest.raises(bench.BenchError, match="records seed"):
        bench.build_table(manifest)
    write_record(run, {"success_rate": 0.4}, seed=100, schema=2)
    with pytest.raises(bench.BenchError, match="record schema"):
        bench.build_table(manifest)
    (run / "record.json").write_text("not json\n")
    with pytest.raises(bench.BenchError, match="cannot read"):
        bench.build_table(manifest)


def test_table_refuses_one_record_counted_for_two_seeds(tmp_path):
    root = tmp_path / "root"
    shared = root / "shared"
    manifest = write_manifest(
        root,
        [100, 101],
        runs=[{"seed": 100, "dir": str(shared)}, {"seed": 101, "dir": str(shared)}],
    )
    write_record(shared, {"success_rate": 0.4}, seed=100)
    with pytest.raises(bench.BenchError, match="two runs"):
        bench.build_table(manifest)


def test_table_refuses_a_run_the_manifest_does_not_expect(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100], runs=[{"seed": 101, "dir": str(root / "seed101")}])
    with pytest.raises(bench.BenchError, match="expected seeds"):
        bench.build_table(manifest)


def test_table_refuses_a_malformed_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{\n")
    with pytest.raises(bench.BenchError, match="cannot read"):
        bench.build_table(path)
    path.write_text(json.dumps({"runs": []}) + "\n")
    with pytest.raises(bench.BenchError, match="manifest schema"):
        bench.build_table(path)


def test_table_baseline_deltas_and_regressions(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100, 101])
    write_record(root / "seed100", {"success_rate": 0.4, "mean_dist": 0.9}, seed=100)
    write_record(root / "seed101", {"success_rate": 0.6, "mean_dist": 1.1}, seed=101)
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
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": {"final_eval/success_rate": {"mean": 0.9}}}) + "\n")
    row = bench.build_table(manifest, baseline)
    entry = row["metrics"]["final_eval/success_rate"]
    assert entry["delta"] == pytest.approx(-0.5)
    assert entry["regression"] is None  # the baseline set no threshold


def test_a_zero_threshold_is_a_threshold(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {"final_eval/success_rate": {"mean": 0.5}},
                "thresholds": {
                    "final_eval/success_rate": {"threshold": 0, "higher_is_better": True}
                },
            }
        )
        + "\n"
    )
    entry = bench.build_table(manifest, baseline)["metrics"]["final_eval/success_rate"]
    assert entry["delta"] == pytest.approx(-0.1)
    assert entry["regression"] is True  # any drop at all is past a zero threshold


@pytest.mark.parametrize("mean", [float("nan"), float("inf"), True, "0.4", [0.4]])
def test_table_refuses_a_baseline_mean_that_is_not_a_finite_number(tmp_path, mean):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": {"final_eval/success_rate": {"mean": mean}}}) + "\n")
    with pytest.raises(bench.BenchError, match="finite mean"):
        bench.build_table(manifest, baseline)


@pytest.mark.parametrize(
    "threshold",
    [
        {"higher_is_better": True},
        {"threshold": 0.1, "higher_is_better": "yes"},
        {"threshold": "0.1", "higher_is_better": True},
        {"threshold": True, "higher_is_better": True},
        {"threshold": -0.1, "higher_is_better": True},
        {"threshold": float("nan"), "higher_is_better": True},
        {"threshold": float("inf"), "higher_is_better": True},
        {},
    ],
)
def test_table_refuses_a_malformed_baseline_threshold(tmp_path, threshold):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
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


def test_a_threshold_is_validated_without_a_delta(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {"final_eval/success_rate": {"mean": 0.9}},
                # a threshold for a metric no run emits and no baseline means
                "thresholds": {"final_eval/gone": {"threshold": -1, "higher_is_better": True}},
            }
        )
        + "\n"
    )
    with pytest.raises(bench.BenchError, match="threshold"):
        bench.build_table(manifest, baseline)


def test_table_keeps_a_metric_the_runs_dropped_visible(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {
                    "final_eval/success_rate": {"mean": 0.5},
                    "final_eval/mean_dist": {"mean": 0.9},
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
    # no run emits it: an empty column, not a silently dropped metric
    assert row["metrics"]["final_eval/mean_dist"] == {
        "mean": None,
        "sd": None,
        "n": 0,
        "values": [],
        "delta": None,
        "regression": None,
    }
    assert row["metric_gaps"]["final_eval/mean_dist"] == [100]
    md = run_cli("table", str(manifest), "--baseline", str(baseline), cwd=tmp_path).stdout
    assert "— |  |" in md
    assert "final_eval/mean_dist: seed 100" in md or "final_eval/mean_dist: seeds 100" in md


def test_table_refuses_something_that_is_not_a_baseline(tmp_path):
    root = tmp_path / "root"
    manifest = write_manifest(root, [100])
    write_record(root / "seed100", {"success_rate": 0.4}, seed=100)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": 4}) + "\n")
    with pytest.raises(bench.BenchError, match="not a baseline"):
        bench.build_table(manifest, baseline)
    baseline.write_text("{\n")
    with pytest.raises(bench.BenchError, match="cannot read"):
        bench.build_table(manifest, baseline)
    baseline.write_text(json.dumps({"metrics": 4}) + "\n")
    with pytest.raises(bench.BenchError, match="not a bench manifest"):
        bench.build_table(baseline)


def test_table_formats_md_csv_and_json(tmp_path):
    root = tmp_path / "root"
    runs = [
        {"seed": 100, "dir": str(root / "seed100")},
        {"seed": 101, "dir": str(root / "seed101")},  # missing
    ]
    manifest = write_manifest(root, [100, 101], runs=runs)
    write_record(root / "seed100", {"success_rate": 0.42}, seed=100)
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
        "metric_gaps,final_eval/success_rate mean,final_eval/success_rate sd,"
        "final_eval/success_rate n,final_eval/success_rate delta,"
        "final_eval/success_rate regression",
        "pointmaze,plan_cem,100 101,100,101,,,,0.42,,1,-0.08,true",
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
    write_record(root / "seed100", {"success_rate": float("nan")}, seed=100)
    write_record(root / "seed101", {"success_rate": float("inf")}, seed=101)
    md = run_cli("table", str(manifest), cwd=tmp_path).stdout
    assert "| pointmaze | plan_cem | — |  |" in md  # empty cell: no baseline
    assert "- non-finite (not averaged): final_eval/success_rate: seeds 100, 101" in md


# -- end to end: one submitted task line --------------------------------------------


def test_a_generated_task_line_runs_end_to_end(cluster, tmp_path):
    """A task line, run the way run_array.sbatch runs it (bash -c, from the
    checkout): the shell and hydra quoting survive a comma in every generated
    path, the array index selects its seed, a failed entry records nothing,
    and re-recording reproduces the same record."""
    checkout, env, _ = cluster
    task = checkout / "tasks/task,file.npz"  # a comma: one literal hydra value
    ckpt = checkout / "checkpoints/model,latest.pt"
    for path, content in ((task, b"tasks"), (ckpt, b"weights")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    spec = write_spec(
        checkout,
        overrides=["n_evals=7"],
        dataset={"data_path": "/data/point_maze", "revision": None},
        tasks={"file": "tasks/task,file.npz", "sha256": sha256_file(task)},
        checkpoint={"path": "checkpoints/model,latest.pt", "sha256": sha256_file(ckpt)},
        eval_seeds=[100, 101, 102],
    )
    a_tiny_entry(checkout)  # the entry, not the stub
    image = "registry.example/team/base@sha256:" + "a" * 64
    task_env = record_env(JEPA_IMAGE=image, SIF="/scratch/image.sif")
    bench_dir = tmp_path / "bench,dir"
    result = run_cli("run", str(spec), "--bench-dir", str(bench_dir), cwd=checkout, env=env)
    root = Path(result.stdout.strip().splitlines()[-1]).parent
    commands = (root / "commands.txt").read_text().splitlines()
    assert len(commands) == 3

    # array task 1: the line run_array.sbatch selects for SLURM_ARRAY_TASK_ID=1
    done = subprocess.run(
        ["bash", "-c", commands[1]], cwd=checkout, env=task_env, text=True, capture_output=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    run_dir = root / "seed101"
    record = json.loads((run_dir / "record.json").read_text())
    assert record["suite"] == "pointmaze"
    assert record["seed"] == 101
    assert record["metrics"] == {"final_eval/success_rate": 0.01, "final_eval/mean_dist": 1.5}
    assert record["config"]["seed"] == 101
    assert record["config"]["n_evals"] == 7  # the spec's override reached the entry
    assert record["config"]["task_spec_path"] == str(task)  # the comma survived hydra
    assert record["config"]["ckpt_path"] == str(ckpt)
    provenance = record["provenance"]
    assert provenance["task_sha256"] == sha256_file(task)
    assert provenance["checkpoint_sha256"] == sha256_file(ckpt)
    assert provenance["image"] == {"ref": image, "sif": "/scratch/image.sif"}
    assert provenance["eval_seed"] == 101
    assert provenance["wall_time_s"] >= 0

    # a failed entry records nothing: task 2's entry exits 3
    failed = subprocess.run(
        ["bash", "-c", commands[2]], cwd=checkout, env=task_env, text=True, capture_output=True
    )
    assert failed.returncode == 3
    assert not (root / "seed102" / "record.json").exists()
    stamped = json.loads((root / "seed102" / "provenance.json").read_text())
    assert "end" not in stamped  # the chain stopped at the entry

    # re-running record reproduces the same record, wall time included
    before = (run_dir / "record.json").read_text()
    run_cli("record", "--run", str(run_dir), cwd=checkout, env=task_env)
    assert (run_dir / "record.json").read_text() == before

    md = run_cli("table", str(root / "manifest.json"), cwd=checkout, env=task_env).stdout
    assert "- recorded 1 of 3 seeds: 101" in md
    assert "- missing (no record): 100, 102" in md


# -- per-seed and hf:// task files ---------------------------------------------------


def per_seed_tasks(checkout: Path, seeds=(100, 101, 102)) -> dict:
    """A ``tasks`` block naming one file per seed, the files written."""
    (checkout / "tasks").mkdir(exist_ok=True)
    digests = {}
    for seed in seeds:
        path = checkout / f"tasks/task_spec_s{seed}.npz"
        path.write_bytes(f"tasks {seed}".encode())
        digests[seed] = sha256_file(path)
    return {"file": "tasks/task_spec_s{seed}.npz", "sha256": digests}


def test_a_per_seed_task_file_gives_each_run_its_own_tasks(cluster, tmp_path):
    """``{seed}`` in ``tasks.file`` names one file per evaluation seed: each
    command line reloads its own, and each run's provenance carries its own
    digest."""
    checkout, _, _ = cluster
    spec_body(checkout)
    tasks = per_seed_tasks(checkout)
    checkout, root = a_submitted_suite(cluster, tmp_path, spec_changes={"tasks": tasks})
    lines = (root / "commands.txt").read_text().splitlines()
    for seed, line in zip((100, 101, 102), lines, strict=True):
        path = checkout / f"tasks/task_spec_s{seed}.npz"
        assert f"task_spec_path='{path}'" in shlex.split(line)
        run_cli("begin", "--run", str(root / f"seed{seed}"), cwd=checkout, env=record_env())
        provenance = json.loads((root / f"seed{seed}" / "provenance.json").read_text())
        assert provenance["task_sha256"] == tasks["sha256"][seed]
    snapshot = bench.load_spec(root / "spec.yaml")
    assert snapshot.task_sha256 == {str(seed): tasks["sha256"][seed] for seed in (100, 101, 102)}


def test_a_per_seed_task_file_is_verified_per_seed(cluster, tmp_path):
    checkout, env, _ = cluster
    spec_body(checkout)
    tasks = per_seed_tasks(checkout)
    (checkout / "tasks/task_spec_s101.npz").write_bytes(b"other tasks")
    spec = write_spec(checkout, tasks=tasks)
    result = run_cli(
        "run", str(spec), "--bench-dir", str(tmp_path), cwd=checkout, env=env, ok=False
    )
    assert "task_spec_s101.npz" in result.stderr and "fails its pin" in result.stderr


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        ({"file": "t_s{seed}.npz", "sha256": "a" * 64}, "must map each evaluation seed"),
        ({"file": "t_s{seed}.npz", "sha256": {100: "a" * 64}}, "pins seeds ['100']"),
        (
            {"file": "t.npz", "sha256": {100: "a" * 64, 101: "a" * 64, 102: "a" * 64}},
            "tasks.file must name {seed}",
        ),
        (
            {"file": "t_s{seed}.npz", "sha256": {100: "a" * 64, 101: "a" * 64, 102: "nope"}},
            "tasks.sha256.102",
        ),
    ],
)
def test_a_per_seed_pin_must_match_the_seeds(tmp_path, tasks, message):
    spec = write_spec(tmp_path, tasks=tasks)
    with pytest.raises(bench.BenchError) as err:
        bench.load_spec(spec)
    assert message in str(err.value)


def test_an_hf_task_file_is_fetched_verified_and_passed_as_it_stands(
    cluster, tmp_path, monkeypatch
):
    """An ``hf://`` task file is one file of a dataset repo: submit fetches each
    seed's file and checks its digest, and the command line names the Hub file,
    which the planning entry resolves itself."""
    checkout, _, _ = cluster
    spec_body(checkout)
    local = per_seed_tasks(checkout)
    asked = []

    def resolve(path):
        if not str(path).startswith("hf://"):
            return Path(path)
        asked.append(str(path))
        return checkout / "tasks" / str(path).rsplit("/", 1)[1]

    monkeypatch.setattr(bench, "resolve_hub_file", resolve)
    remote = TASKS_REPO + "/maze/task_spec_s{seed}.npz"
    spec = write_spec(checkout, tasks={"file": remote, "sha256": local["sha256"]})
    manifest_path = run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")
    assert asked == [remote.replace("{seed}", str(seed)) for seed in (100, 101, 102)]
    lines = (manifest_path.parent / "commands.txt").read_text().splitlines()
    for seed, line in zip((100, 101, 102), lines, strict=True):
        assert f"task_spec_path='{remote.replace('{seed}', str(seed))}'" in shlex.split(line)

    (checkout / "tasks/task_spec_s100.npz").write_bytes(b"moved")
    with pytest.raises(bench.BenchError, match="fails its pin"):
        run_suite_here(cluster, monkeypatch, spec, tmp_path / "bench")


def test_an_hf_task_file_that_cannot_be_fetched_refuses_the_run(cluster, tmp_path, monkeypatch):
    checkout, _, _ = cluster

    def offline(path):
        raise OSError("offline")

    monkeypatch.setattr(bench, "resolve_hub_file", offline)
    body = spec_body(checkout)
    body["tasks"]["file"] = TASKS_REPO + "/task_spec.npz"
    with pytest.raises(bench.BenchError, match="cannot fetch the task file"):
        run_suite_here(cluster, monkeypatch, dump_spec(checkout, body), tmp_path / "bench")


# -- a matrix of suites ---------------------------------------------------------------


TASKS_REPO = "hf://org/tasks@" + "ab" * 20


def a_matrix(**changes) -> dict:
    body = {
        "name": "r9",
        "entry": "projects/dummy/plan.py",
        "config": "plan_mpc",
        "overrides": ["n_evals=50"],
        "eval_seeds": [100, 101],
        "sbatch": ["--gres=gpu:1", "--time=2:00:00"],
        "planners": {"gd": ["planner=gd"], "cem": ["planner=cem"]},
        "envs": {
            "umaze": {
                "overrides": ["env=point_maze"],
                "dataset": {"data_path": "hf://org/point_maze", "revision": "a" * 40},
                "tasks": {
                    "hard": {
                        "file": TASKS_REPO + "/umaze/hard/task_spec_s{seed}.npz",
                        "sha256": {100: "1" * 64, 101: "2" * 64},
                    }
                },
                "models": {
                    "svreg": {"path": "hf://org/r9-umaze-svreg@" + "b" * 40, "sha256": "3" * 64},
                    "sg": {"path": "hf://org/r9-umaze-sg@" + "c" * 40, "sha256": "4" * 64},
                },
            },
            "pusht": {
                "overrides": ["env=pusht", "goal_H=25"],
                "dataset": {"data_path": "${DATASET_DIR}/pusht"},
                "tasks": {"seg25": {"file": "tasks/pusht.npz", "sha256": "5" * 64}},
                "models": {"svreg": {"path": "ckpt/pusht.pt", "sha256": "6" * 64}},
            },
        },
    }
    body.update(changes)
    return body


def write_matrix(root: Path, body: dict) -> Path:
    path = root / "r9.yaml"
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def test_expand_writes_one_valid_spec_per_cell(tmp_path):
    """Environments x their task sets x their models x planners, each a spec
    ``run`` takes: the suite named after its cell, overrides in common,
    environment, planner order."""
    paths = bench.expand_matrix(write_matrix(tmp_path, a_matrix()), tmp_path / "specs")
    assert [path.stem for path in paths] == [
        "r9-umaze-hard-svreg-gd",
        "r9-umaze-hard-svreg-cem",
        "r9-umaze-hard-sg-gd",
        "r9-umaze-hard-sg-cem",
        "r9-pusht-seg25-svreg-gd",
        "r9-pusht-seg25-svreg-cem",
    ]
    spec = bench.load_spec(paths[1])
    assert spec.suite == "r9-umaze-hard-svreg-cem"
    assert (spec.entry, spec.config) == ("projects/dummy/plan.py", "plan_mpc")
    assert spec.overrides == ["n_evals=50", "env=point_maze", "planner=cem"]
    assert spec.data_path == "hf://org/point_maze@" + "a" * 40
    assert spec.task_file == TASKS_REPO + "/umaze/hard/task_spec_s{seed}.npz"
    assert spec.task_sha256 == {"100": "1" * 64, "101": "2" * 64}
    assert (spec.ckpt_path, spec.ckpt_sha256) == ("hf://org/r9-umaze-svreg@" + "b" * 40, "3" * 64)
    assert spec.eval_seeds == [100, 101]
    assert spec.sbatch == ["--gres=gpu:1", "--time=2:00:00"]
    # a ${NAME} path stays as written: it is expanded when the suite is run
    assert bench.load_spec(paths[-1]).data_path == "${DATASET_DIR}/pusht"
    assert paths[0].read_text().startswith("# Generated from the matrix r9.yaml")


def test_expand_cli_prints_the_specs_under_the_bench_root(tmp_path):
    matrix = write_matrix(tmp_path, a_matrix())
    result = run_cli("expand", str(matrix), "--bench-dir", str(tmp_path / "bench"), cwd=ROOT)
    lines = result.stdout.split()
    assert len(lines) == 6
    assert lines[0] == str(tmp_path / "bench/specs/r9/r9-umaze-hard-svreg-gd.yaml")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"planners": {}}, "planners must be a non-empty mapping"),
        ({"planners": {"c/em": []}}, "becomes part of a suite name"),
        ({"extra": 1}, "unknown field(s) ['extra']"),
        ({"eval_seeds": [100]}, "the r9-umaze-hard-svreg-gd cell is not a valid suite"),
    ],
)
def test_expand_refuses_a_malformed_matrix(tmp_path, changes, message):
    with pytest.raises(bench.BenchError) as err:
        bench.expand_matrix(write_matrix(tmp_path, a_matrix(**changes)), tmp_path / "specs")
    assert message in str(err.value)


@pytest.mark.parametrize("address", ["hf://org/tasks@main/t.npz", "hf://org/tasks/t.npz"])
def test_an_hf_task_file_must_name_a_commit(cluster, address):
    """The planning entry downloads the file again after its digest was checked,
    so a branch, a tag or no revision at all is refused."""
    checkout, _, _ = cluster
    body = spec_body(checkout)
    body["tasks"]["file"] = address
    with pytest.raises(bench.BenchError, match="must name a full commit"):
        bench.load_spec(dump_spec(checkout, body))


def test_expand_refuses_cells_whose_names_collide(tmp_path):
    body = a_matrix()
    cell = body["envs"].pop("pusht")
    body["envs"] = {
        "a-b": {**cell, "tasks": {"c": cell["tasks"]["seg25"]}},
        "a": {**cell, "tasks": {"b-c": cell["tasks"]["seg25"]}},
    }
    with pytest.raises(bench.BenchError, match="two cells are both named r9-a-b-c-svreg-gd"):
        bench.expand_matrix(write_matrix(tmp_path, body), tmp_path / "specs")


def test_expand_cli_names_the_default_folder_after_the_matrix(tmp_path):
    matrix = write_matrix(tmp_path, a_matrix()).rename(tmp_path / "experiment.yaml")
    result = run_cli("expand", str(matrix), "--bench-dir", str(tmp_path / "bench"), cwd=ROOT)
    assert result.stdout.split()[0] == str(tmp_path / "bench/specs/r9/r9-umaze-hard-svreg-gd.yaml")


def write_matrix_folder(root: Path, body: dict) -> Path:
    """The matrix as a folder: common.yaml, then one file per environment."""
    folder = root / "suites"
    folder.mkdir()
    envs = body.pop("envs")
    (folder / bench.MATRIX_COMMON).write_text(json.dumps(body, indent=2) + "\n")
    for env, cell in envs.items():
        (folder / f"{env}.yaml").write_text(json.dumps({env: cell}, indent=2) + "\n")
    return folder


def test_expand_reads_a_matrix_folder_like_the_one_file(tmp_path):
    """common.yaml holds what the suites share and every other file its
    environments, read in file-name order; the specs are the same ones."""
    one = bench.expand_matrix(write_matrix(tmp_path, a_matrix()), tmp_path / "one")
    folder = bench.expand_matrix(write_matrix_folder(tmp_path, a_matrix()), tmp_path / "folder")
    assert sorted(p.name for p in folder) == sorted(p.name for p in one)
    assert folder[0].stem == "r9-pusht-seg25-svreg-gd"  # pusht.yaml sorts first
    body = {p.name: p.read_text().split("\n", 1)[1] for p in one}  # past the header comment
    assert {p.name: p.read_text().split("\n", 1)[1] for p in folder} == body


def test_expand_refuses_a_matrix_folder_without_its_common_file(tmp_path):
    folder = write_matrix_folder(tmp_path, a_matrix())
    (folder / bench.MATRIX_COMMON).unlink()
    with pytest.raises(bench.BenchError, match=r"needs a common\.yaml"):
        bench.expand_matrix(folder, tmp_path / "specs")


def test_expand_refuses_envs_in_the_common_file(tmp_path):
    folder = write_matrix_folder(tmp_path, a_matrix())
    (folder / bench.MATRIX_COMMON).write_text(json.dumps(a_matrix(), indent=2) + "\n")
    with pytest.raises(bench.BenchError, match="envs belong in the folder's other files"):
        bench.expand_matrix(folder, tmp_path / "specs")


def test_expand_refuses_a_shared_key_in_an_environment_file(tmp_path):
    folder = write_matrix_folder(tmp_path, a_matrix())
    (folder / "pusht.yaml").write_text(json.dumps({"eval_seeds": [100]}) + "\n")
    with pytest.raises(
        bench.BenchError, match=r"pusht\.yaml: eval_seeds .* belongs in common\.yaml"
    ):
        bench.expand_matrix(folder, tmp_path / "specs")


def test_expand_refuses_a_yml_file_in_a_matrix_folder(tmp_path):
    folder = write_matrix_folder(tmp_path, a_matrix())
    (folder / "pusht.yaml").rename(folder / "pusht.yml")
    with pytest.raises(bench.BenchError, match=r"reads \*\.yaml files; rename \['pusht\.yml'\]"):
        bench.expand_matrix(folder, tmp_path / "specs")


def test_a_spec_from_a_matrix_folder_names_the_folder_with_its_parent(tmp_path):
    paths = bench.expand_matrix(write_matrix_folder(tmp_path, a_matrix()), tmp_path / "specs")
    header = paths[0].read_text().splitlines()[0]
    assert (
        header == f"# Generated from the matrix {tmp_path.name}/suites: edit that, not this file."
    )


def test_expand_refuses_an_environment_defined_in_two_files(tmp_path):
    folder = write_matrix_folder(tmp_path, a_matrix())
    (folder / "again.yaml").write_text((folder / "pusht.yaml").read_text())
    with pytest.raises(bench.BenchError, match=r"pusht is already defined in again\.yaml"):
        bench.expand_matrix(folder, tmp_path / "specs")


def test_expand_refuses_an_incomplete_environment(tmp_path):
    body = a_matrix()
    del body["envs"]["pusht"]["models"]
    with pytest.raises(bench.BenchError, match=r"envs.pusht is missing \['models'\]"):
        bench.expand_matrix(write_matrix(tmp_path, body), tmp_path / "specs")

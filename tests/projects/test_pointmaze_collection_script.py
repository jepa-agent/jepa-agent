"""Shell orchestration tests use a fake collector; no MuJoCo or data generation."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "projects/yolo-jepa/sbatch/collect_pointmaze_ego.sh"


@pytest.mark.parametrize("versions,count", [("v1", 24), ("v2", 24), ("v1 v2", 48)])
def test_collection_skips_existing_outputs(tmp_path, versions, count):
    existing = tmp_path / "point_maze/umaze_ego_sparse_r25_yolo_fs5_N1_T5000"
    existing.mkdir(parents=True)
    log = tmp_path / "calls"
    shim = tmp_path / "shim.sh"
    shim.write_text('python() { printf "%s\\n" "$*" >> "$CALL_LOG"; }\n')
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env={
            **os.environ,
            "DATASET_DIR": str(tmp_path),
            "VERSIONS": versions,
            "BASH_ENV": str(shim),
            "CALL_LOG": str(log),
        },
        text=True,
        capture_output=True,
        check=True,
    )
    calls = log.read_text().splitlines()
    assert len(calls) == count - int("v2" in versions)
    assert not any(str(existing) in call for call in calls)
    if "v2" in versions:
        assert "Skipping existing output:" in result.stdout
    for call in calls:
        assert ("--agent-radius 0.25 --ego-cam-back 0.2" in call) == ("_r25_" in call)
    if versions == "v2":
        assert all("_r25_yolo_" in call for call in calls)

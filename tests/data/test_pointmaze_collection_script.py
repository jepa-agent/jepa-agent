"""Shell orchestration tests use a fake collector; no MuJoCo or data generation."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/collect_pointmaze_ego.sh"


@pytest.mark.parametrize("styles,count", [("sparse", 4), ("uniform sparse dense unique", 16)])
def test_collection_skips_existing_outputs(tmp_path, styles, count):
    existing = tmp_path / "point_maze/umaze_ego_sparse_driving_v1_fs5_N1_T5000"
    existing.mkdir(parents=True)
    log = tmp_path / "calls"
    shim = tmp_path / "shim.sh"
    shim.write_text('python() { printf "%s\\n" "$*" >> "$CALL_LOG"; }\n')
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env={
            **os.environ,
            "DATASET_DIR": str(tmp_path),
            "WALL_STYLES": styles,
            "BASH_ENV": str(shim),
            "CALL_LOG": str(log),
        },
        text=True,
        capture_output=True,
        check=True,
    )
    calls = log.read_text().splitlines()
    assert len(calls) == count - 1
    assert not any(str(existing) in call for call in calls)
    assert "Skipping existing output:" in result.stdout
    for call in calls:
        assert "--agent-radius 0.25 --ego-cam-back 0.10" in call
        assert "--no-forward-only" in call
        assert "--maze-scale 2" in call
        assert "--exploration drive" in call
        assert "_driving_v1_" in call

"""Shell orchestration tests use a fake python; no MuJoCo or data generation."""

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "projects/svreg/collect_pointmaze_ego.sh"


def run(tmp_path, **env):
    log = tmp_path / "calls"
    shim = tmp_path / "shim.sh"
    shim.write_text('python() { printf "%s\\n" "$*" >> "$CALL_LOG"; }\n')
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env={
            **os.environ,
            "DATASET_DIR": str(tmp_path),
            "BASH_ENV": str(shim),
            "CALL_LOG": str(log),
            **env,
        },
        text=True,
        capture_output=True,
        check=True,
    )
    return log.read_text().splitlines() if log.exists() else [], result.stdout


def test_collects_train_and_val_then_packs_each_maze(tmp_path):
    calls, _ = run(tmp_path)
    collect = [c for c in calls if c.startswith("-m jepa_agent.data.envs.point_maze_ego.collect ")]
    packs = [c for c in calls if "point_maze_ego pack" in c]
    assert len(collect) == 4 and len(packs) == 2
    for call in collect:
        assert "--view egocentric --wall-style unique --wall-seed 0" in call
        assert "--maze-scale 2.0 --exploration drive --escape" in call
        assert '"thrust_ar": 0.6, "turn_ar": 0.5, "thrust_noise": 0.5, "turn_noise": 0.6' in call
        assert "--agent-radius 0.25 --ego-cam-back 0.10" in call
        assert "--frameskip 5 --render-size 224" in call
    umaze_train, umaze_val, medium_train, medium_val = collect
    assert "--maze u_maze" in umaze_train and "--seed 0 --frames 5000" in umaze_train
    assert "--maze u_maze" in umaze_val and "--seed 42 --frames 5000" in umaze_val
    assert "--maze medium" in medium_train and "--seed 0 --frames 20000" in medium_train
    assert "--maze medium" in medium_val and "--seed 42 --frames 5000" in medium_val
    assert packs[0].endswith(f"--out {tmp_path}/point_maze_ego_umaze_unique")
    assert packs[1].endswith(f"--out {tmp_path}/point_maze_ego_medium_unique")


def test_skips_existing_roots(tmp_path):
    (tmp_path / "point_maze_ego_umaze_unique").mkdir()
    calls, stdout = run(tmp_path)
    assert "Skipping existing output:" in stdout
    assert not any("u_maze" in c or "umaze_unique" in c for c in calls)
    assert len(calls) == 3


def test_mazes_selects_and_keep_raw_keeps_collections(tmp_path):
    (tmp_path / "point_maze_ego_medium_unique.raw/train").mkdir(parents=True)
    (tmp_path / "point_maze_ego_medium_unique.raw/train/manifest.json").write_text("{}")
    (tmp_path / "point_maze_ego_medium_unique.raw/val").mkdir()  # incomplete: recollected
    calls, _ = run(tmp_path, MAZES="medium", KEEP_RAW="1")
    assert len(calls) == 2  # the complete raw train collection is reused
    assert "--seed 42" in calls[0]
    assert (tmp_path / "point_maze_ego_medium_unique.raw/train").is_dir()

"""Validate and serve native-cable preview artifacts without a simulator."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from jepa_agent.envs.isaaclab.cable_preview.contract import validate_trajectory, write_json


def _file(root: Path, path: Path) -> Path:
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"artifact escapes collection: {path.name}")
    return path


def _manifest(root: Path) -> dict:
    manifest = json.loads(_file(root, root / "manifest.json").read_text())
    entries = manifest.get("episodes", [])
    if manifest.get("format") != "isaaclab-rope-preview-v1" or not 1 <= len(entries) <= 32:
        raise ValueError("expected a native-cable preview with 1..32 episodes")
    for i, entry in enumerate(entries):
        if type(entry.get("id")) is not int or entry["id"] != i:
            raise ValueError("episode IDs must be contiguous integers starting at zero")
        pushes = entry.get("pushes")
        if type(pushes) is not int or pushes < 1:
            raise ValueError(f"episode {i}: invalid pushes")
        if type(entry.get("rows")) is not int or entry["rows"] != pushes + 1:
            raise ValueError(f"episode {i}: invalid observation row count")
        for key in ["seed", "contacts", "video_frames"]:
            if type(entry.get(key)) is not int or entry[key] < 0:
                raise ValueError(f"episode {i}: invalid {key}")
        for key in ["duration_s", "mean_motion_mm"]:
            value = entry.get(key)
            if not isinstance(value, int | float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"episode {i}: invalid {key}")
        metrics = entry.get("metrics", [])
        if type(pushes) is not int or pushes < 1 or len(metrics) != pushes:
            raise ValueError(f"episode {i}: inconsistent pushes/metrics")
        if [m["push"] for m in metrics] != list(range(1, pushes + 1)):
            raise ValueError(f"episode {i}: inconsistent push numbering")
        if entry["contacts"] != sum(m["collision_detected"] for m in metrics):
            raise ValueError(f"episode {i}: inconsistent contact count")
    return manifest


def validate_batch(data: Path) -> dict:
    """Decode every video, check aligned arrays, and write QA, ZIP and checksums."""
    root = Path(data).resolve()
    manifest = _manifest(root)
    checks = []
    trajectories = []
    for e in manifest["episodes"]:
        i = e["id"]
        ep = root / "episodes" / f"{i:03d}"
        count = e["pushes"]
        rows = count + 1
        with np.load(_file(root, ep / "trajectory.npz"), allow_pickle=False) as a:
            validate_trajectory(a)
            if len(a["states"]) != rows:
                raise ValueError(f"episode {i}: row count differs from declared pushes")
            poses = a["states"][:, :84].reshape(rows, 12, 7)
            for t, m in enumerate(e["metrics"]):
                d = np.linalg.norm(poses[t, :, None, :3] - poses[t + 1, None, :, :3], axis=-1)
                cd = float(d.min(0).mean() + d.min(1).mean())
                if not np.isclose(cd, m["chamfer_m"], atol=2e-6):
                    raise ValueError(f"episode {i}: Chamfer metric mismatch")
                if not np.isclose(a["timestamps_s"][t + 1], m["end_time_s"]):
                    raise ValueError(f"episode {i}: timestamp mismatch")
            changed = np.any(np.diff(a["frames"].astype(np.int16), axis=0) != 0, axis=(1, 2, 3))
            motion = np.array([m["chamfer_m"] for m in e["metrics"]])
            if ((~changed) & (motion > 0.003)).any():
                raise ValueError(f"episode {i}: moving rope with stale RGB")
            xyz = poses[:, :, :3]
            off_table = bool(
                (
                    (xyz[:, :, 0] < -0.15)
                    | (xyz[:, :, 0] > 1.15)
                    | (np.abs(xyz[:, :, 1]) > 0.45)
                    | (xyz[:, :, 2] < -0.01)
                    | (xyz[:, :, 2] > 0.1)
                ).any()
            )
            checks.append(
                {
                    "episode": i,
                    "finite": True,
                    "rows": rows,
                    "changed_frames": int(changed.sum()),
                    "off_table": off_table,
                    "min_rope_z_m": float(xyz[:, :, 2].min()),
                    "max_rope_z_m": float(xyz[:, :, 2].max()),
                }
            )
        for filename in ["initial.png", "final.png"] + [f"frame_{k:02d}.png" for k in range(rows)]:
            if _file(root, ep / filename).stat().st_size == 0:
                raise ValueError(f"empty episode artifact: {ep / filename}")
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_read_frames",
                    "-of",
                    "json",
                    str(_file(root, ep / "rollout.mp4")),
                ]
            )
        )["streams"][0]
        if (probe["width"], probe["height"]) != (672, 366) or int(probe["nb_read_frames"]) != e[
            "video_frames"
        ]:
            raise ValueError(f"episode {i}: unexpected video dimensions/frame count")
        checks[-1]["video_decoded_frames"] = int(probe["nb_read_frames"])
        trajectories.extend([ep / "trajectory.npz", ep / "metadata.json"])
        print("verified", i, flush=True)
    allm = [m for e in manifest["episodes"] for m in e["metrics"]]
    qa = {
        "episodes": len(checks),
        "pushes": len(allm),
        "observations": sum(c["rows"] for c in checks),
        "finite_arrays": True,
        "outgoing_alignment": True,
        "all_videos_decoded": True,
        "no_stale_frames_with_motion_over_3mm": True,
        "identical_adjacent_frames": sum(c["rows"] - 1 - c["changed_frames"] for c in checks),
        "collision_candidates": sum(m["collision_detected"] for m in allm),
        "collision_candidate_rate": sum(m["collision_detected"] for m in allm) / len(allm),
        "median_chamfer_mm": float(np.median([m["chamfer_m"] for m in allm])) * 1000,
        "max_home_tip_error_mm": max(m["home_tip_error_m"] for m in allm) * 1000,
        "max_idle_drift_mm_over_5s": max(manifest["idle_drift_m_over_5s"]) * 1000,
        "off_table_episode_ids": [c["episode"] for c in checks if c["off_table"]],
        "per_episode": checks,
        "limitations": manifest["limitations"],
    }
    write_json(root / "qa.json", qa)
    with NamedTemporaryFile(dir=root, prefix=".trajectories-", delete=False) as f:
        temporary = Path(f.name)
        try:
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for path in [
                    *trajectories,
                    root / "manifest.json",
                    root / "qa.json",
                    root / "scene_config.json",
                ]:
                    z.write(_file(root, path), str(path.relative_to(root)))
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(root / "trajectories.zip")
    finally:
        temporary.unlink(missing_ok=True)
    checksums = {
        str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(root.rglob("*"))
        if f.is_file() and not f.is_symlink() and f.name != "checksums.json"
    }
    write_json(root / "checksums.json", checksums)
    return qa


def create_app(data: Path):
    """Read-only static routes, including byte-range video requests."""
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    data = Path(data).resolve()
    if (data / "manifest.json").exists():
        _manifest(data)
    html = files("jepa_agent.envs.isaaclab.cable_preview").joinpath("index.html").read_text()

    async def index(request):
        return HTMLResponse(html)

    return Starlette(routes=[Route("/", index), Mount("/data", StaticFiles(directory=data))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8532)
    parser.add_argument(
        "--validate", action="store_true", help="write QA/archive/checksums and exit"
    )
    args = parser.parse_args()
    if args.validate:
        print(json.dumps(validate_batch(args.data), indent=2))
    else:
        import uvicorn

        uvicorn.run(create_app(args.data), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

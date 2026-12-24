"""CPU synthetic controls; no simulator, checkpoint, or downloaded dataset."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from jepa_agent.evaluation import pointmaze_cost_geometry as m


def test_hand_computed_geodesics_and_no_corner_cutting():
    grid = m.MazeGrid(m.parse_maze("#####\\#OOO#\\###O#\\#OOO#\\#####"), 1, offset=0)
    nodes, errors = grid.snap(np.array([[1, 1], [3, 1], [1, 2], [2, 3]]))
    np.testing.assert_equal(errors, 0)
    distances = grid.distances(nodes[0])
    assert distances[tuple(nodes[1])] == 6
    assert distances[tuple(nodes[2])] == 1
    assert distances[tuple(nodes[3])] == 3
    open_grid = m.MazeGrid(np.full((3, 3), 11), 1, offset=0)
    assert open_grid.distances((0, 0))[2, 2] == pytest.approx(2 * np.sqrt(2))
    disconnected = m.MazeGrid(np.array([[11, 10], [10, 11]]), 1, offset=0)
    assert np.isinf(disconnected.distances((0, 0))[1, 1])


def test_qpos_coordinate_offset_and_fine_grid():
    grid = m.MazeGrid(np.array([[11]]), 0.1)
    assert grid.xy[:, 0].min() == pytest.approx(-0.65)
    assert grid.xy[:, 0].max() == pytest.approx(0.25)
    assert grid.distances((0, 0))[9, 0] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="divide"):
        m.MazeGrid(np.array([[11]]), 0.3)


def corridor_fixture():
    # A thin synthetic U wall gives a nonempty <1 / >2 subset. Actual maze
    # walls are one unit thick, so this strict subset can be empty in real data.
    grid = m.MazeGrid(np.full((7, 31), 11), 1, offset=0)
    grid.free[:] = False
    grid.free[0, :] = grid.free[6, :] = grid.free[:, 0] = True
    grid.resolution = 0.1
    nodes = np.array([[0, 0], [0, 10], [0, 20], [0, 30], [6, 30]])
    xy = nodes * 0.1
    geo = np.stack([grid.distances(node)[tuple(nodes.T)] for node in nodes])
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 3], [3, 4]])
    return xy, geo, pairs


def test_xy_and_geodesic_embedding_controls():
    pytest.importorskip("torch")
    xy, geo, pairs = corridor_fixture()
    a, b = pairs.T
    euclidean = np.linalg.norm(xy[a] - xy[b], axis=1)
    costs = m.geometry.pair_costs(m.geometry.build_objective(0), xy[:, None], pairs)
    metrics = m.pair_metrics(costs, geo[a, b], euclidean, pairs)
    assert metrics["spearman_euclidean"] == pytest.approx(1)
    assert metrics["partial_spearman_geodesic_given_euclidean"] is None
    assert m.wall_crossing(costs, geo[a, b], euclidean, 1, 2)["fraction_ranked_far"] == 0
    # Classical MDS of this path metric is exactly a one-dimensional embedding.
    center = np.eye(len(xy)) - np.ones((len(xy), len(xy))) / len(xy)
    eigenvalues, vectors = np.linalg.eigh(-0.5 * center @ geo**2 @ center)
    embedding = vectors[:, eigenvalues > 1e-10] * np.sqrt(eigenvalues[eigenvalues > 1e-10])
    costs = m.geometry.pair_costs(m.geometry.build_objective(0), embedding[:, None], pairs)
    assert m.wall_crossing(costs, geo[a, b], euclidean, 1, 2)["fraction_ranked_far"] == 1


def test_output_schema_and_knn():
    pytest.importorskip("torch")
    xy = np.column_stack([np.repeat(np.arange(6), 6), np.tile(np.arange(6), 6)]).astype(float)
    frames = dict(
        xy=xy,
        visual=xy[:, None],
        proprio=xy[:, None],
        episode=np.repeat([0, 1], 18),
        step=np.tile(np.arange(18), 2),
    )
    args = SimpleNamespace(
        seed=7,
        max_anchors=12,
        goals_per_anchor=30,
        frameskip=1,
        alpha=1.0,
        readout_frames=30,
        readout_alpha=0.01,
        min_geodesic=3,
        wall_max_euclidean=1,
        wall_min_geodesic=2,
    )
    result = m.analyze(frames, m.MazeGrid(np.full((6, 6), 11), 1, offset=0), args)
    json.dumps(result, allow_nan=False)
    assert "xy_readout" in result
    assert result["xy_readout"]["r2_mean"] > 0.99
    for mode in ("visual", "visual_proprio"):
        block = result["costs"][mode]
        assert block["wall_crossing"]["fraction_ranked_far"] is None
        for name in ("random", "geo3"):
            assert {
                "spearman_geodesic",
                "spearman_euclidean",
                "partial_spearman_geodesic_given_euclidean",
                "goal_ranking",
                "knn_xy_overlap",
            } <= block[name].keys()
            for k in ("5", "10", "20"):
                overlap = block[name]["knn_xy_overlap"][k]
                assert overlap["overlap"] in (None, 1.0)


def test_subsets_are_in_maze_cells():
    """Doubling the world with maze_scale=2 keeps the same pairs in every subset."""
    pytest.importorskip("torch")
    xy = np.column_stack([np.repeat(np.arange(6), 6), np.tile(np.arange(6), 6)]).astype(float)
    args = SimpleNamespace(
        seed=7,
        max_anchors=12,
        goals_per_anchor=30,
        frameskip=1,
        alpha=1.0,
        readout_frames=30,
        readout_alpha=0.01,
        min_geodesic=3,
        wall_max_euclidean=3,
        wall_min_geodesic=2,
    )
    blocks = []
    for scale in (1, 2):
        frames = dict(
            xy=scale * xy,
            visual=xy[:, None],
            episode=np.repeat([0, 1], 18),
            step=np.tile(np.arange(18), 2),
        )
        grid = m.MazeGrid(np.full((6, 6), 11), scale, offset=0, maze_scale=scale)
        blocks.append(m.analyze(frames, grid, args)["costs"]["visual"])
    assert blocks[0]["geo3"]["n_pairs"] > 0
    assert blocks[0]["wall_crossing"]["n_pairs"] > 0
    for name in ("random", "geo3", "wall_crossing"):
        assert blocks[0][name]["n_pairs"] == blocks[1][name]["n_pairs"]
    assert blocks[0]["geo3"]["spearman_geodesic"] == pytest.approx(
        blocks[1]["geo3"]["spearman_geodesic"]
    )


def test_empty_and_disconnected_metrics():
    result = m.pair_metrics(
        np.array([1.0]), np.array([np.inf]), np.array([1.0]), np.array([[0, 1]])
    )
    assert result["n_pairs"] == 0
    assert result["n_disconnected"] == 1
    assert result["spearman_geodesic"] is None
    assert result["goal_ranking"]["concordance"] is None
    json.dumps(result, allow_nan=False)


def test_layout_from_run_config():
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"dataset": {"data_path": "hf://jepa-agent/ja-benchmark/medmaze"}})
    assert m.resolve_layout(cfg)[0] == "medium"
    cfg.dataset.data_path = "hf://jepa-agent/ja-benchmark@" + "0" * 40 + "/umaze"
    assert m.resolve_layout(cfg)[0] == "u_maze"
    cfg.dataset.data_path = "/data/point_maze_medium"
    assert m.resolve_layout(cfg)[0] == "medium"
    cfg.env = {"kwargs": {"maze": "u_maze_eval"}}
    assert m.resolve_layout(cfg)[0] == "u_maze_eval"


def test_sampled_loader_reads_only_selected_frames(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    root = tmp_path / "valid"
    (root / "obses").mkdir(parents=True)
    torch.save(torch.tensor([100, 100]), root / "seq_lengths.pth")
    torch.save(torch.arange(800).reshape(2, 100, 4), root / "states.pth")
    for ep in range(2):
        torch.save(
            torch.zeros(100, 2, 2, 3, dtype=torch.uint8), root / "obses" / f"episode_{ep:03d}.pth"
        )
    seen = []

    def encode(model, transform, raw, device, proprio):
        seen.append(len(raw))
        return {"visual": np.zeros((len(raw), 1, 2))}

    monkeypatch.setattr(m.geometry, "encode_latent_frames", encode)
    cfg = OmegaConf.create(
        {
            "dataset": {"data_path": str(tmp_path / "train"), "valid_data_path": str(root)},
            "frameskip": 2,
        }
    )
    args = SimpleNamespace(
        valid_data=None,
        seed=0,
        max_episodes=1,
        frames_per_episode=7,
        chunk_size=3,
        device="cpu",
        proprio_stats=None,
    )
    frames, metadata = m.load_frames(
        cfg, SimpleNamespace(encoder=SimpleNamespace(modalities=("visual",))), None, args
    )
    assert sum(seen) == 7
    assert len(metadata["episodes"]) == 1
    np.testing.assert_equal(frames["step"] % 2, 0)
    assert len(frames["xy"]) == 7


def test_a_converted_collection_gives_the_legacy_held_out_frames(tmp_path, monkeypatch):
    """The LeRobot val split is the legacy seed-42 split written down, so the
    sampled episodes, steps, states and pixels are the same on both layouts."""
    torch = pytest.importorskip("torch")
    try:
        import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
    except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
        pytest.skip("torchcodec/FFmpeg unavailable")
    from omegaconf import OmegaConf

    from jepa_agent.data.lerobot import convert_frames

    legacy = tmp_path / "legacy"
    (legacy / "obses").mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    n, steps, size = 12, 10, 16
    torch.save(torch.full((n,), steps), legacy / "seq_lengths.pth")
    torch.save(torch.rand(n, steps, 4, generator=g).double(), legacy / "states.pth")
    torch.save(torch.rand(n, steps, 2, generator=g) - 0.5, legacy / "actions.pth")
    for ep in range(n):
        frames = torch.randint(0, 256, (steps, size, size, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, legacy / "obses" / f"episode_{ep:03d}.pth")
    converted = tmp_path / "v3"
    convert_frames(legacy, converted, fps=10, split_ratio=0.5, preset="ultrafast")

    def held_out(data_path):
        seen = []

        def encode(model, transform, raw, device, proprio):
            seen.append(np.array(raw))
            return {"visual": np.zeros((len(raw), 1, 2))}

        monkeypatch.setattr(m.geometry, "encode_latent_frames", encode)
        cfg = OmegaConf.create(
            {"dataset": {"data_path": str(data_path), "split_ratio": 0.5}, "frameskip": 2}
        )
        args = SimpleNamespace(
            valid_data=None,
            seed=3,
            max_episodes=4,
            frames_per_episode=3,
            chunk_size=2,
            device="cpu",
            proprio_stats=None,
        )
        model = SimpleNamespace(encoder=SimpleNamespace(modalities=("visual",)))
        frames, _ = m.load_frames(cfg, model, None, args)
        return frames, np.concatenate(seen)

    old, old_pixels = held_out(legacy)
    new, new_pixels = held_out(converted)
    assert len(set(old["episode"])) == 4
    for key in ("episode", "step", "xy"):
        np.testing.assert_array_equal(new[key], old[key])
    np.testing.assert_array_equal(new_pixels, old_pixels)
    with pytest.raises(ValueError, match="one LeRobot split"):
        m.held_out_split(converted / "val", explicit=None)


def test_temporal_neighbours_are_excluded():
    frames = dict(
        xy=np.zeros((3, 2)), visual=np.zeros((3, 1, 2)), episode=np.zeros(3), step=np.arange(3)
    )
    args = SimpleNamespace(seed=0, max_anchors=3, goals_per_anchor=3, frameskip=1, min_geodesic=3)
    with pytest.raises(ValueError, match="no eligible"):
        m.analyze(frames, m.MazeGrid(np.full((2, 2), 11)), args)


@pytest.mark.parametrize("radius,expected", [("missing", 0), (None, 0.1), (0.25, 0.25)])
def test_cli_report_schema(tmp_path, monkeypatch, radius, expected):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"env": {"kwargs": {"maze": "medium"}}})
    if radius != "missing":
        cfg.env.kwargs.agent_radius = radius
    monkeypatch.setattr(m.geometry, "load_latent_model", lambda *a: (cfg, None, None, None))
    monkeypatch.setattr(m, "load_frames", lambda *a: ({}, {"frameskip": 1}))
    monkeypatch.setattr(m, "analyze", lambda *a: {"costs": {}, "xy_readout": {}})
    output = tmp_path / "probe.json"
    m.main(["--run", str(tmp_path), "--output", str(output)])
    report = json.loads(output.read_text())
    assert {
        "schema_version",
        "run",
        "checkpoint",
        "seed",
        "layout",
        "maze",
        "sampling",
        "parameters",
        "geometry",
        "results",
    } <= report.keys()
    assert report["layout"] == "medium"
    assert report["geometry"]["particle_radius"] == expected


def test_heading_readout_and_variance_subspaces():
    # An exact orthogonal control, duplicated across held-out episodes. Latent
    # variance is 4 units in xy and 1 in heading: fractions 4/5 and 1/5.
    theta = np.linspace(-np.pi, np.pi, 128, endpoint=False)
    xy = np.column_stack([2 * np.sin(2 * theta), 2 * np.cos(2 * theta)])
    visual = np.column_stack([xy, np.sin(theta), np.cos(theta)])
    frames = dict(
        xy=np.tile(xy, (2, 1)),
        visual=np.tile(visual, (2, 1)),
        heading=np.tile(theta, 2),
        episode=np.repeat([0, 1], 128),
        step=np.tile(np.arange(128), 2),
    )
    args = SimpleNamespace(seed=0, frameskip=1, readout_frames=128, readout_alpha=0.0)
    position = m.xy_readout(frames, args)
    heading = m.heading_readout(frames, args)
    assert position["r2_mean"] == pytest.approx(1)
    assert heading["r2_per_axis"] == pytest.approx([1, 1])
    assert position["latent_variance_fraction"] == pytest.approx(0.8)
    assert heading["latent_variance_fraction"] == pytest.approx(0.2)
    assert m.readout_variance_fraction(np.ones((8, 4)), np.ones((4, 2))) is None
    assert m.readout_variance_fraction(visual, np.zeros((4, 2))) == 0
    assert m.heading_readout({"xy": xy}, args)["skipped"] == "heading not stored"


def test_radius_erodes_grid_and_lengthens_corner_paths():
    maze = m.parse_maze(m.MAZE_SPECS["u_maze"])
    legacy = m.MazeGrid(maze, 0.1)
    eroded = m.MazeGrid(maze, 0.1, agent_radius=0.25)
    assert eroded.free.sum() < legacy.free.sum()
    for center in np.argwhere(maze == m.WALL) - 0.2:
        distance = np.linalg.norm(np.maximum(np.abs(eroded.xy - center) - 0.5, 0), axis=1)
        assert np.all(distance >= 0.25 - 1e-12)
    points = np.array([[0.8, 0.8], [2.8, 0.8]])
    a, _ = legacy.snap(points)
    b, _ = eroded.snap(points)
    assert eroded.distances(b[0])[tuple(b[1])] >= legacy.distances(a[0])[tuple(a[1])]
    for radius in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="agent_radius"):
            m.MazeGrid(maze, agent_radius=radius)


@pytest.mark.parametrize("filename", ["resolved_config.yaml", ".hydra/config.yaml"])
def test_probe_reads_training_run_config(tmp_path, monkeypatch, filename):
    monkeypatch.setenv("DATASET_DIR", str(tmp_path / "data"))
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "dataset:\n  data_path: ${oc.env:DATASET_DIR}/train\n"
        "  valid_data_path: ${dataset.data_path}_val\n"
    )
    cfg = m.geometry.load_run_config(tmp_path)
    assert cfg.dataset.data_path == str(tmp_path / "data/train")
    assert cfg.dataset.valid_data_path == str(tmp_path / "data/train_val")


def test_probe_prefers_legacy_resolved_config(tmp_path):
    (tmp_path / "resolved_config.yaml").write_text("seed: 7\n")
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra/config.yaml").write_text("seed: 0\n")
    assert m.geometry.load_run_config(tmp_path).seed == 7


def test_scaled_grid_matches_scaled_coordinates_and_distances():
    maze = m.parse_maze(m.MAZE_SPECS["u_maze"])
    a = m.MazeGrid(maze, resolution=0.1, offset=-0.2, agent_radius=0.125)
    b = m.MazeGrid(maze, resolution=0.2, offset=-0.2, agent_radius=0.25, maze_scale=2)
    np.testing.assert_array_equal(a.free, b.free)
    np.testing.assert_allclose(b.xy, 2 * a.xy)
    np.testing.assert_allclose(b.distances(b.indices[0]), 2 * a.distances(a.indices[0]))


def test_a_model_with_proprio_encodes_its_proprio_part():
    """The geometry helpers ask the encoder's modalities whether it fuses proprio."""
    torch = pytest.importorskip("torch")
    from hydra import compose, initialize_config_module

    from jepa_agent.evaluation.pointmaze_geometry import encode_latent_frames
    from jepa_agent.models import build_jepa_wm

    overrides = [
        "+model=jepa_wm",
        "model/encoder=resnet_spatial",
        "model.encoder.dim=8",
        "model.image_size=32",
        "model/head@model.heads.decoder=none",
        "model/objective=latent",
    ]
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=overrides)
    model = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=4).eval()
    raw = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    latent = encode_latent_frames(model, None, raw, torch.device("cpu"))
    assert set(latent) == {"visual", "proprio"} and latent["proprio"].shape[0] == 3

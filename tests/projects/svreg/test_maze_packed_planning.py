"""Fresh paper-data checkpoints plan against raw-step maze collections offline."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("torchvision")
pytest.importorskip("pyarrow")
pytest.importorskip("hydra")
pytest.importorskip("imageio")

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from jepa_agent.data.lerobot import convert_frames  # noqa: E402
from jepa_agent.models.checkpoint import load_checkpoint  # noqa: E402
from jepa_agent.planning.runner import run_planning  # noqa: E402
from jepa_agent.training import Trainer  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[3] / "projects/svreg/configs"


def config(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def collection(tmp_path, name, width, length):
    """Write two synthetic episodes through the production LeRobot converter."""
    source = tmp_path / f"{name}_source"
    (source / "obses").mkdir(parents=True)
    generator = torch.Generator().manual_seed(4)
    states = torch.zeros(2, length, 4)
    states[:, :, 0] = 1.0
    states[:, :, 1] = torch.linspace(1.0, 2.0, length)
    torch.save(states, source / "states.pth")
    torch.save(torch.rand(2, length, width, generator=generator) * 2 - 1, source / "actions.pth")
    torch.save(torch.full((2,), length), source / "seq_lengths.pth")
    for episode in range(2):
        frames = torch.randint(0, 256, (length, 32, 32, 3), generator=generator, dtype=torch.uint8)
        torch.save(frames, source / f"obses/episode_{episode:03d}.pth")
    root = tmp_path / name
    convert_frames(source, root, splits={"train": [0], "val": [1]}, preset="ultrafast")
    return root


@pytest.mark.env
@pytest.mark.parametrize("maze", ["umaze", "medium"])
def test_paper_checkpoint_trains_resumes_and_plans(tmp_path, monkeypatch, maze):
    mujoco = pytest.importorskip("mujoco")
    # CI supplies MUJOCO_GL=osmesa. Probe only the renderer; failures in the
    # actual simulator, training or planning below must fail the test.
    try:
        renderer = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 32, 32)
    except Exception as exc:
        pytest.skip(f"GL renderer unavailable: {exc}")
    renderer.close()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        packed = collection(tmp_path, "packed", width=10, length=6)
        raw = collection(tmp_path, "raw", width=2, length=30)
        monkeypatch.chdir(tmp_path)
        cfg = config(
            f"paper/{maze}/svreg",
            [
                "model.image_size=32",
                "model.encoder.dim=8",
                "model.encoder.pool=avg",
                "model.predictor.num_hist=2",
                "model.predictor.depth=1",
                "model.predictor.heads=2",
                "model.predictor.mlp_dim=16",
                "training.batch_size=2",
                "training.num_workers=0",
                "training.max_steps=2",
                "training.save_every_x_iterations=0",
            ],
        )
        expected = {"umaze": "svreg_point_maze_umaze_5k", "medium": "svreg_point_maze_medium_20k"}
        assert cfg.frameskip == 1
        assert cfg.dataset.data_path.startswith(f"hf://jepa-agent/{expected[maze]}@")
        cfg.dataset.data_path = str(packed)
        trainer = Trainer(cfg)
        trainer.run()
        checkpoint = tmp_path / "checkpoints/model_latest.pt"
        saved = load_checkpoint(checkpoint)
        assert saved.norm_stats is not None
        assert saved.action_dim == 10 and saved.meta["frameskip"] == 1
        assert torch.equal(saved.norm_stats["action_mean"], torch.zeros(10))
        assert torch.equal(saved.norm_stats["action_std"], torch.ones(10))
        # Resuming on packed rows must retain the stored width and finish a step.
        cfg.training.max_steps = 3
        resumed = Trainer(cfg)
        assert resumed.global_step == 2
        assert resumed.train_traj_dset.action_mean.shape == (10,)
        resumed.run()
        assert resumed.global_step == 3

        for suffix in ("", "_easy"):
            plan = config(f"paper/plan_{maze}{suffix}")
            assert plan.task_source == "file" and plan.frameskip == 5
            with open_dict(plan):
                plan.ckpt_path = str(checkpoint)
                plan.dataset.data_path = str(raw)
                plan.dataset.transform.img_size = 32
                plan.env.kwargs.render_size = 32
                plan.task_source = "dset"
                plan.min_start_measures = {}
                plan.n_evals = 1
                plan.goal_H = 5
                plan.max_replans = 1
                plan.planner.horizon_env_steps = 5
                plan.planner.opt_steps = 1
                plan.planner.num_samples = 4
                plan.planner.topk = 2
            result = run_planning(plan)
            assert np.isfinite(result["final_eval/success_rate"])
            with np.load(tmp_path / "episodes.npz") as episodes:
                # Executing a replan proves the planner used a 10-D model action
                # and converted it into five 2-D raw moves.
                assert episodes["actions"].shape == (1, 1, 10)
                assert episodes["exec_actions"].shape == (1, 5, 2)
                assert episodes["num_fs_actions"].tolist() == [1]
                assert np.isfinite(episodes["exec_actions"]).all()
            assert (tmp_path / "logs.json").is_file()
    finally:
        torch.set_num_threads(previous_threads)

"""Saved task context is resolved before building the execution environment."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("gymnasium")
pytest.importorskip("imageio")

from omegaconf import OmegaConf

from jepa_agent.envs.config import EnvConfig
from jepa_agent.goals import ObsGoal
from jepa_agent.modalities import Modality
from jepa_agent.planning.runner import load_task_environment
from jepa_agent.planning.tasks import TaskSpec


def save_task(path, environment):
    TaskSpec(
        environment=environment,
        state_0=np.zeros((2, 2)),
        state_g=np.ones((2, 2)),
        params=[{}, {}],
        goal=ObsGoal(obs={Modality.PROPRIO: np.ones((2, 1, 2))}),
        goal_H=3,
        seeds=[123, 456],
    ).save(path)


def test_file_restores_environment_and_seeds_before_construction(tmp_path):
    environment = EnvConfig(
        name="tworoom", kwargs={"render_size": 48, "wall_location": 45}
    ).resolve()
    path = tmp_path / "task.npz"
    save_task(path, environment)
    cfg = OmegaConf.create(
        {
            "task_source": "file",
            "task_spec_path": str(path),
            "n_evals": 2,
            "seed": 999,
            "env": {"name": "pusht", "kwargs": {"color": "Blue"}},
        }
    )
    restored, task = load_task_environment(cfg)
    assert restored == environment
    assert task is not None and task.seeds == [123, 456]
    cfg.n_evals = 1
    with pytest.raises(ValueError, match="n_evals"):
        load_task_environment(cfg)


def test_standalone_environment_file_is_reusable(tmp_path):
    environment = EnvConfig(name="tworoom", kwargs={"wall_location": 45})
    path = tmp_path / "env.yaml"
    environment.save(path)
    cfg = OmegaConf.create(
        {
            "task_source": "random_state",
            "env_config_path": str(path),
            "env": {"name": "pusht", "kwargs": {}},
        }
    )
    restored, task = load_task_environment(cfg)
    assert task is None and restored == environment.resolve()
    assert restored.kwargs["door_location"] == 30


def test_explicit_environment_assertion_rejects_mismatch(tmp_path):
    task_path = tmp_path / "task.npz"
    save_task(task_path, EnvConfig(name="tworoom", kwargs={"wall_location": 45}).resolve())
    expected_path = tmp_path / "expected.yaml"
    EnvConfig(name="tworoom", kwargs={"wall_location": 22}).save(expected_path)
    cfg = OmegaConf.create(
        {
            "task_source": "file",
            "task_spec_path": str(task_path),
            "env_config_path": str(expected_path),
            "n_evals": 2,
        }
    )
    with pytest.raises(ValueError, match="config mismatch"):
        load_task_environment(cfg)

import json
import subprocess
import sys

import numpy as np
import pytest

from jepa_agent.data.trajectory import Trajectory
from jepa_agent.modalities import Modality


def make_trajectory(*, with_states=True):
    states = np.arange(12, dtype=np.float32).reshape(6, 2)
    return Trajectory(
        observations={
            Modality.PROPRIO: states,
            Modality.VISUAL: np.zeros((6, 8, 8, 3), dtype=np.uint8),
        },
        actions=np.diff(states, axis=0),
        states=states if with_states else None,
        params={"wall_location": np.int64(45), "camera": {"enabled": np.bool_(True)}},
    )


@pytest.mark.parametrize("with_states", [False, True])
def test_recording_round_trip_and_interval(tmp_path, with_states):
    trajectory = make_trajectory(with_states=with_states)
    path = tmp_path / "episode.npz"
    trajectory.save(path)
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            assert data[key].dtype != object
        meta = json.loads(str(data["meta"]))
        assert set(meta) == {"version", "params"}  # data has no task or environment dependency
    loaded = Trajectory.load(path)
    assert all(isinstance(key, Modality) for key in loaded.observations)
    window = loaded.select(1, 4)
    np.testing.assert_array_equal(window.actions, trajectory.actions[1:4])
    np.testing.assert_array_equal(
        window.observations[Modality.PROPRIO], trajectory.observations[Modality.PROPRIO][1:5]
    )
    assert window.params == {"wall_location": 45, "camera": {"enabled": True}}
    assert (window.states is not None) == with_states
    if with_states:
        np.testing.assert_array_equal(window.states, trajectory.states[1:5])


@pytest.mark.parametrize("interval", [(-1, 2), (1, 1), (1, 6)])
def test_invalid_interval(interval):
    with pytest.raises(ValueError, match="start < goal"):
        make_trajectory().select(*interval)


def test_alignment_is_validated():
    with pytest.raises(ValueError, match="T\\+1"):
        Trajectory(observations={Modality.PROPRIO: np.zeros((3, 2))}, actions=np.zeros((3, 2)))


def test_portable_data_import_needs_no_training_or_simulator_packages():
    script = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'gymnasium', 'pymunk', 'sapien'}:
            raise ImportError('Optional package imported: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from jepa_agent.data import Trajectory
from jepa_agent.envs.config import EnvConfig
from jepa_agent.goals import ObsGoal, TextGoal
from jepa_agent.modalities import Modality
from jepa_agent.planning.task_spec import TaskSpec
from dataclasses import replace
import tempfile
from pathlib import Path
import numpy as np
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)
    trajectory = Trajectory(
        observations={'proprio': np.array([[0., 0.], [1., 1.]])},
        actions=np.ones((1, 2)), states=np.array([[0., 0.], [1., 1.]]),
    )
    trajectory.save(path / 'episode.npz')
    task = TaskSpec.from_trajectories(
        environment=EnvConfig(name='offline'),
        trajectories=[Trajectory.load(path / 'episode.npz')], seeds=[17],
    )
    task.save(path / 'task.npz')
    restored = TaskSpec.load(path / 'task.npz')
    assert restored.seeds == [17]
    assert isinstance(restored.goal, ObsGoal)
    assert next(iter(restored.goal.obs)) is Modality.PROPRIO
    replace(task, goal=TextGoal('reach the target')).save(path / 'text.npz')
    assert TaskSpec.load(path / 'text.npz').goal == TextGoal('reach the target')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

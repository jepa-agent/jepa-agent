"""CPU checks for the optional simulator's Python boundary and lazy loading."""

import sys
from types import ModuleType

import numpy as np
import pytest

from jepa_agent.envs.isaaclab.rope.vector import RopeVectorAgentEnv
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv

SCENE_MODULE = "jepa_agent.envs.isaaclab.rope.scene"


@pytest.fixture(params=[RopeAgentEnv, lambda: RopeVectorAgentEnv(2)], ids=["scalar", "vector"])
def env(request):
    return request.param()


@pytest.mark.parametrize("minor", [13, 14])
def test_unsupported_python_fails_before_importing_simulator(monkeypatch, env, minor):
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    monkeypatch.setitem(sys.modules, SCENE_MODULE, None)
    with pytest.raises(RuntimeError, match=r"Python 3\.12.*3\." + str(minor)):
        _ = env.scene


def test_missing_extra_explains_installation_on_python312(monkeypatch, env):
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    monkeypatch.setitem(sys.modules, "isaaclab", None)
    monkeypatch.setitem(sys.modules, SCENE_MODULE, None)
    with pytest.raises(ImportError, match="envs-isaaclab"):
        _ = env.scene


def test_python312_builds_scene_lazily_and_reuses_it(monkeypatch, env):
    from importlib.machinery import ModuleSpec

    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    isaaclab = ModuleType("isaaclab")
    isaaclab.__spec__ = ModuleSpec("isaaclab", loader=None)
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab)
    scene_module = ModuleType(SCENE_MODULE)

    class Scene:
        def __init__(self, config, device):
            self.config = config
            self.device = device

    monkeypatch.setattr(scene_module, "RopeScene", Scene, raising=False)
    monkeypatch.setitem(sys.modules, SCENE_MODULE, scene_module)
    assert env._scene is None
    scene = env.scene
    assert scene.config is env.scene_config
    assert scene.device == env._device
    assert env.scene is scene


@pytest.mark.parametrize("minor", [12, 13, 14])
def test_pure_evaluation_needs_no_simulator(monkeypatch, env, minor):
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    monkeypatch.setitem(sys.modules, "isaaclab", None)
    monkeypatch.setitem(sys.modules, SCENE_MODULE, None)
    env = RopeAgentEnv() if isinstance(env, RopeAgentEnv) else RopeVectorAgentEnv(2)
    poses = np.zeros((2, 7), dtype=np.float32)
    poses[:, 0] = [0.4, 0.5]
    poses[:, 6] = 1.0
    state = poses.ravel()
    if isinstance(env, RopeAgentEnv):
        assert env.evaluate(state, state).success
    else:
        states = np.stack([state, state])
        assert env.evaluate(states, [state, state])["success"].all()
    assert env._scene is None


def test_registry_reports_unsupported_python_before_simulator_import(monkeypatch):
    pytest.importorskip("gymnasium")
    from jepa_agent.envs.registration import make_env

    monkeypatch.setattr(sys, "version_info", (3, 13, 0))
    monkeypatch.setitem(sys.modules, SCENE_MODULE, None)
    env = make_env("isaaclab_rope")
    assert isinstance(env, RopeAgentEnv)
    with pytest.raises(RuntimeError, match=r"requires Python 3\.12"):
        _ = env.scene

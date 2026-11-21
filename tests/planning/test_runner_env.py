"""Native simulator batches must not become multiple process-global scenes."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("accelerate")
from omegaconf import OmegaConf

from jepa_agent.envs.isaaclab.rope.vector import RopeVectorAgentEnv
from jepa_agent.planning.runner import build_vector_env


def rope_config(**overrides):
    return OmegaConf.create(
        {
            "env": {
                "name": "isaaclab_rope",
                "sync_only": True,
                "vector_cls": "jepa_agent.envs.isaaclab.rope.vector.RopeVectorAgentEnv",
                "kwargs": {"image_size": 64},
            },
            "agent": {"per_sample": False},
            "n_evals": 3,
            "corruption": None,
            **overrides,
        }
    )


def test_rope_planning_uses_one_native_batch():
    env = build_vector_env(rope_config(), use_sync=True)
    try:
        assert isinstance(env, RopeVectorAgentEnv)
        assert env.num_envs == 3
        assert env.image_size == 64
        assert env._scene is None
    finally:
        env.close()


def test_native_batch_rejects_per_sample_before_constructing_scenes():
    with pytest.raises(ValueError, match="per_sample"):
        build_vector_env(rope_config(agent={"per_sample": True}), use_sync=True)

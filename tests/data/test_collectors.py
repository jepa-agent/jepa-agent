import os
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("pyarrow")
pytest.importorskip("einops")


@pytest.mark.parametrize("collector", ["dmc", "metaworld"])
def test_collectors_preserve_a_running_writers_staging(collector, monkeypatch, tmp_path):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")

    from jepa_agent.data.lerobot import converting_path, staging_path
    from jepa_agent.hub import lock_beside

    final = tmp_path / "collection"
    raw, converting = staging_path(final), converting_path(final)
    for folder in (raw, converting):
        folder.mkdir()
        (folder / "episode").write_bytes(b"running episode")

    def assert_locked():
        with pytest.raises(FileExistsError, match="another writer"):
            lock_beside(final)

    env = SimpleNamespace(close=lambda: None)

    def make_env(*args, **kwargs):
        assert_locked()
        return env

    collect: Any  # the collector under test; its module globals are patched below
    if collector == "dmc":
        from jepa_agent.data.envs.dmc.collect import collect

        kwargs = dict(
            output=final,
            env_name="dmc_reacher_hard",
            episodes=2,
            steps=2,
            image_size=2,
            action_repeat=1,
            seed=0,
            workers=1,
            render_backend="egl",
        )
        monkeypatch.setitem(collect.__globals__, "_make_env", make_env)
        monkeypatch.setitem(
            collect.__globals__,
            "_collect_episode",
            lambda e, p, j: (
                j[0],
                np.zeros((2, 4)),
                np.zeros((2, 2)),
            ),
        )
        monkeypatch.setitem(collect.__globals__, "version", lambda name: "test")
        env.env = SimpleNamespace(control_timestep=lambda: 0.02)
    else:
        from jepa_agent.data.envs.metaworld import collect as metaworld_collect

        collect = metaworld_collect.collect
        kwargs = dict(task="drawer-open-v3", out_dir=str(final), n_episodes=1, max_steps=0)
        monkeypatch.setitem(
            sys.modules,
            "metaworld.policies",
            SimpleNamespace(
                ENV_POLICY_MAP={"drawer-open-v3": lambda: None},
            ),
        )
        monkeypatch.setattr(metaworld_collect, "MetaworldAgentEnv", make_env)
        env.env = SimpleNamespace(
            set_task=lambda task: None,
            reset=lambda: None,
            dt=0.02,
            unwrapped=SimpleNamespace(model=SimpleNamespace(nq=1, nv=1)),
        )
        env._tasks = [None]
        env._mw_obs = lambda: np.zeros(39)
        env._frame = lambda: np.zeros((2, 2, 3), dtype=np.uint8)
        env._task = SimpleNamespace(
            build_state=lambda *args: np.zeros(50), native_success=lambda *args: 0.0
        )
        env.action_dim = 4

    def conversion(*args, **kwargs):
        assert_locked()
        raise RuntimeError("conversion failed")

    monkeypatch.setitem(collect.__globals__, "convert_staged", conversion)
    held = lock_beside(final)
    try:
        with pytest.raises(FileExistsError, match="another writer"):
            collect(**kwargs)
        for folder in (raw, converting):
            assert (folder / "episode").read_bytes() == b"running episode"
    finally:
        os.close(held)

    with pytest.raises(RuntimeError, match="conversion failed"):
        collect(**kwargs)
    os.close(lock_beside(final))  # conversion failure releases the collector's lock

    old = tmp_path / f".{final.name}.old-interrupted" / final.name
    old.mkdir(parents=True)
    (old / "episode").write_bytes(b"old episode")
    with pytest.raises(FileExistsError, match="exists"):
        collect(**kwargs)
    assert (final / "episode").read_bytes() == b"old episode"
    assert not old.parent.exists()
    os.close(lock_beside(final))

"""OGBench point-maze env against the converted mmbench2 collections (data-gated).

Set ``OGBENCH_COLLECTIONS`` to the directory holding ``og-point-<maze>-1k``
collections (see ``jepa_agent.data.envs.ogbench_convert``) to enable these; they
skip otherwise. Two tiers:

- state-only (no sim): the transcribed success criterion calls the expert split's
  final states successes and its initial states failures — the only check of
  ``eval`` against ground truth that runs on CPU nodes.
- ``gpu``/``env``: restore an expert episode's recorded initial state and replay
  its recorded actions; the point dynamics are deterministic, so the agent xy must
  track the collection's. The acceptance test for restore / action-repeat / render.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.envs.ogbench.state import OBS_SCALE, TASKS  # noqa: E402

ROOT = os.environ.get("OGBENCH_COLLECTIONS")
TASK_DIRS = {
    "ogbench_point_arena": "og-point-arena-1k",
    "ogbench_point_maze": "og-point-maze-1k",
    "ogbench_point_bottleneck": "og-point-bottleneck-1k",
    "ogbench_point_circle": "og-point-circle-1k",
    "ogbench_point_spiral": "og-point-spiral-1k",
}

pytestmark = pytest.mark.skipif(ROOT is None, reason="OGBENCH_COLLECTIONS not set")


def _collection(task):
    path = Path(ROOT or "") / TASK_DIRS[task]
    if not (path / "manifest.json").exists():
        pytest.skip(f"no collection at {path}")
    manifest = json.loads((path / "manifest.json").read_text())
    states = torch.load(path / "states.pth", weights_only=True)
    actions = torch.load(path / "actions.pth", weights_only=True)
    lengths = torch.load(path / "seq_lengths.pth", weights_only=True)
    return path, manifest, states, actions, lengths


def _range(manifest, split):
    for entry in manifest["episode_index_map"]:
        if entry["split"] == split:
            lo, hi = entry["global_range"]
            return range(lo, hi + 1)
    pytest.skip(f"split {split!r} not in collection")


@pytest.mark.parametrize("task", sorted(TASK_DIRS))
def test_expert_final_states_succeed(task):
    _, manifest, states, _, lengths = _collection(task)
    spec = TASKS[task]

    def rate(split, pos):
        hits = []
        for e in _range(manifest, split):
            idx = 0 if pos == "init" else int(lengths[e]) - 1
            s = states[e, idx, : spec.state_dim].double().numpy()
            hits.append(spec.eval(s, s).success)
        return float(np.mean(hits))

    final, init = rate("expert", "final"), rate("expert", "init")
    print(f"{task}: expert final={final:.2f} init={init:.2f}")
    assert final >= 0.9, f"{task}: expert final-state success only {final:.2f}"
    assert final > init, f"{task}: criterion does not separate solved from start"


@pytest.mark.parametrize("task", sorted(TASK_DIRS))
def test_state_layout_matches_collection(task):
    _, _, states, actions, _ = _collection(task)
    spec = TASKS[task]
    live_state = int((states.abs().amax(dim=(0, 1)) > 0).nonzero().max()) + 1
    assert live_state == spec.state_dim
    live_action = int((actions.abs().amax(dim=(0, 1)) > 0).nonzero().max()) + 1
    assert live_action >= spec.action_dim


@pytest.mark.gpu
@pytest.mark.env
@pytest.mark.parametrize("task", sorted(TASK_DIRS))
def test_expert_replay_tracks_collection(task):
    pytest.importorskip("ogbench", exc_type=ImportError)
    from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

    _path, manifest, states, actions, lengths = _collection(task)
    spec = TASKS[task]
    e = _range(manifest, "expert")[0]
    ttl = int(lengths[e])
    rec_states = states[e, :ttl, : spec.state_dim].double().numpy()
    rec_actions = actions[e, : ttl - 1, : spec.action_dim].numpy()  # outgoing, unnormalized

    env = OGBenchAgentEnv(task=task, image_size=64)
    try:
        _obs0, state0 = env.prepare(seed=0, init_state=rec_states[0])
    except Exception as exc:  # no EGL on this node
        pytest.skip(f"OGBench renderer unavailable: {exc}")
    try:
        obses, _r, _d, infos = env.step_multiple(rec_actions)
    finally:
        env.close()

    xy = spec.layout["xy"]
    restore_err = np.abs((state0[xy] - rec_states[0, xy]) * OBS_SCALE).max()
    replay_xy = infos["state"][:, xy] * OBS_SCALE
    rec_xy = rec_states[1:, xy] * OBS_SCALE
    traj_err = np.abs(replay_xy - rec_xy).max(axis=1)
    print(
        f"{task}: restore xy err {restore_err:.2e}, "
        f"replay xy err first5 {traj_err[:5].max():.3f} max {traj_err.max():.3f}, "
        f"frame {obses['visual'].shape[1:]}"
    )
    assert restore_err < 1e-4  # restore is exact
    assert traj_err[:5].max() < 0.5  # deterministic point dynamics track early steps
    assert obses["visual"].shape[1:] == (64, 64, 3)

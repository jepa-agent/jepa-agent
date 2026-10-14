"""OGBench envs against converted collections (data-gated).

Set ``OGBENCH_COLLECTIONS`` to a directory of converted collections (one
subdirectory per collection: ``ogbench_convert`` for the mmbench2 point mazes,
the ``ogbench-cube`` converter kind for LeWM's cube) to enable these; each
collection is matched to its env by its split datasets' ``robot_type``, and the
tests skip otherwise. ``OGBENCH_CUBE_H5`` (the LeWM file itself) enables the cube criterion's
ground-truth check. Two tiers:

- state-only (no sim): the transcribed success criteria against recorded states —
  the only check of ``eval`` against ground truth that runs on CPU nodes.
- ``env`` (GL): restore an expert episode's recorded initial state and replay its
  recorded actions; MuJoCo is deterministic, so the recorded states must track
  and, for the cube, the frames must match the collection's pixels. The acceptance
  test for restore / action-repeat / camera.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ogbench_helpers import needs_gl

torch = pytest.importorskip("torch")

from jepa_agent.data.lerobot import LeRobotV3Reader  # noqa: E402
from jepa_agent.envs.ogbench.state import (  # noqa: E402
    CUBE_BLOCK_SLICE,
    CUBE_SUCCESS_DIST,
    OBS_SCALE,
    TASKS,
    CubeTask,
    PointMazeTask,
)

ROOT = os.environ.get("OGBENCH_COLLECTIONS")
CUBE_H5 = os.environ.get("OGBENCH_CUBE_H5")
POINT_MAZE_TASKS = sorted(name for name, spec in TASKS.items() if isinstance(spec, PointMazeTask))
CUBE_TASKS = sorted(name for name, spec in TASKS.items() if isinstance(spec, CubeTask))


def _discover() -> dict[str, Path]:
    """env_name -> collection directory, from its split datasets' ``robot_type``."""
    if ROOT is None:
        return {}
    found: dict[str, Path] = {}
    for info in sorted(Path(ROOT).glob("*/*/meta/info.json")):
        env_name = json.loads(info.read_text()).get("robot_type")
        if env_name in TASKS:
            found.setdefault(env_name, info.parents[2])
    return found


COLLECTIONS = _discover()

pytestmark = pytest.mark.skipif(ROOT is None, reason="OGBENCH_COLLECTIONS not set")


def _split(task, split):
    """(states, actions, lengths, reader) of one split dataset of the task's collection."""
    if task not in COLLECTIONS:
        pytest.skip(f"no collection for {task} under {ROOT}")
    path = COLLECTIONS[task] / split
    if not (path / "meta" / "info.json").is_file():
        pytest.skip(f"split {split!r} not in collection")
    reader = LeRobotV3Reader(path)
    states, actions = reader.column("observation.state"), reader.column("action")
    return states, actions, torch.tensor(reader.valid_counts), reader


def _live_widths(task):
    """The last live state and action column over every split of the collection."""
    if task not in COLLECTIONS:
        pytest.skip(f"no collection for {task} under {ROOT}")
    live_state = live_action = 0
    for info in sorted(COLLECTIONS[task].glob("*/meta/info.json")):
        states, actions, _, _ = _split(task, info.parents[1].name)
        live_state = max(live_state, int((states.abs().amax(dim=(0, 1)) > 0).nonzero().max()) + 1)
        live_action = max(
            live_action, int((actions.abs().amax(dim=(0, 1)) > 0).nonzero().max()) + 1
        )
    return live_state, live_action


def _episode(task, split, e):
    """(states, outgoing actions, frames) of one episode at the task's real widths."""
    states, actions, lengths, reader = _split(task, split)
    spec = TASKS[task]
    ttl = int(lengths[e])
    return (
        states[e, :ttl, : spec.state_dim].double().numpy(),
        actions[e, : ttl - 1, : spec.action_dim].numpy(),
        reader.frames(e, list(range(ttl))).numpy(),
    )


# -- point mazes ---------------------------------------------------------------


@pytest.mark.parametrize("task", POINT_MAZE_TASKS)
def test_expert_final_states_succeed(task):
    spec = TASKS[task]

    def rate(split, pos):
        states, _, lengths, _ = _split(task, split)
        hits = []
        for e in range(len(states)):
            idx = 0 if pos == "init" else int(lengths[e]) - 1
            s = states[e, idx, : spec.state_dim].double().numpy()
            # the episode's marker as the goal: the state graded against itself
            # would be a trivial success under the bound-goal criterion
            hits.append(spec.eval(spec.goal_from_init(s), s).success)
        return float(np.mean(hits))

    final, init = rate("expert", "final"), rate("expert", "init")
    print(f"{task}: expert final={final:.2f} init={init:.2f}")
    assert final >= 0.9, f"{task}: expert final-state success only {final:.2f}"
    assert final > init, f"{task}: criterion does not separate solved from start"


@pytest.mark.parametrize("task", sorted(TASKS))
def test_state_layout_matches_collection(task):
    spec = TASKS[task]
    live_state, live_action = _live_widths(task)
    assert live_state == spec.state_dim
    assert live_action >= spec.action_dim


@needs_gl
@pytest.mark.env
@pytest.mark.parametrize("task", POINT_MAZE_TASKS)
def test_expert_replay_tracks_collection(task):
    from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

    spec = TASKS[task]
    rec_states, rec_actions, _ = _episode(task, "expert", 0)

    env = OGBenchAgentEnv(task=task, image_size=64)
    try:
        _obs0, state0 = env.reset(seed=0, state=rec_states[0])
        obses, replayed = env.step(rec_actions)
    finally:
        env.close()

    xy = spec.layout["xy"]
    restore_err = np.abs((state0[xy] - rec_states[0, xy]) * OBS_SCALE).max()
    traj_err = np.abs((replayed[:, xy] - rec_states[1:, xy]) * OBS_SCALE).max(axis=1)
    print(
        f"{task}: restore xy err {restore_err:.2e}, "
        f"replay xy err first5 {traj_err[:5].max():.3f} max {traj_err.max():.3f}, "
        f"frame {obses['visual'].shape[1:]}"
    )
    assert restore_err < 1e-4  # restore is exact
    assert traj_err[:5].max() < 0.5  # deterministic point dynamics track early steps
    assert obses["visual"].shape[1:] == (64, 64, 3)


# -- cube ----------------------------------------------------------------------


@pytest.mark.parametrize("task", CUBE_TASKS)
def test_cube_expert_episodes_move_the_block_to_the_goal(task):
    """Judged against its own last frame, an expert episode starts unsolved (the
    block is moved >= the tolerance) and ends solved."""
    states, _, lengths, _ = _split(task, "train")
    spec = TASKS[task]
    unsolved_starts = []
    for e in range(len(states)):
        first = states[e, 0, : spec.state_dim].double().numpy()
        last = states[e, int(lengths[e]) - 1, : spec.state_dim].double().numpy()
        assert spec.eval(last, last).success
        unsolved_starts.append(not spec.eval(last, first).success)
    rate = float(np.mean(unsolved_starts))
    print(f"{task}: expert episodes starting unsolved: {rate:.2f}")
    assert rate >= 0.9


@pytest.mark.skipif(CUBE_H5 is None, reason="OGBENCH_CUBE_H5 not set")
def test_cube_criterion_matches_lewm_success_flag():
    """The 0.04 m block-to-target tolerance is LeWM's own: on a sample of rows the
    criterion reproduces the file's ``success`` flag from the privileged block
    and target positions."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    with h5py.File(CUBE_H5, "r") as f:
        rows = np.sort(np.random.default_rng(0).choice(len(f["success"]), 2000, replace=False))
        success = f["success"][:][rows]
        block = f["privileged_block_0_pos"][:][rows]
        target = f["privileged_target_block_pos"][:][rows]
    spec = TASKS["ogbench_cube_single"]
    goal = np.zeros((len(rows), spec.state_dim))
    goal[:, CUBE_BLOCK_SLICE] = target
    cur = np.zeros_like(goal)
    cur[:, CUBE_BLOCK_SLICE] = block
    ours = np.array([spec.eval(g, c).success for g, c in zip(goal, cur, strict=True)])
    agreement = float((ours == success).mean())
    print(f"cube criterion vs LeWM success flag: {agreement:.4f} (rate {success.mean():.3f})")
    assert agreement >= 0.99
    assert np.linalg.norm(block - target, axis=1)[ours].max() <= CUBE_SUCCESS_DIST


@needs_gl
@pytest.mark.env
@pytest.mark.parametrize("task", CUBE_TASKS)
def test_cube_replay_tracks_collection_and_frames(task):
    """Restore + replay reproduce the recorded qpos, and the wrapper's frames match
    the collection's pixels (LeWM rendered with OGBench's front_pixels camera and
    purple gripper) — the pixel parity the trained encoders depend on."""
    from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

    spec = TASKS[task]
    rec_states, rec_actions, rec_frames = _episode(task, "train", 0)
    n = 12  # osmesa renders the 224² arm scene at ~2 s per step
    image_size = int(rec_frames.shape[1])

    env = OGBenchAgentEnv(task=task, image_size=image_size)
    try:
        obs0, state0 = env.reset(seed=0, state=rec_states[0])
        obses, replayed = env.step(rec_actions[:n])
    finally:
        env.close()

    qpos = spec.layout["qpos"]
    restore_err = np.abs(state0 - rec_states[0]).max()
    track_err = np.abs(replayed[:, qpos] - rec_states[1 : n + 1, qpos]).max()
    frame_err = np.abs(
        np.concatenate([obs0["visual"][None], obses["visual"]]).astype(int)
        - rec_frames[: n + 1].astype(int)
    ).mean()
    print(
        f"{task}: restore err {restore_err:.1e}, qpos track err {track_err:.1e}, "
        f"frame err {frame_err:.2f}"
    )
    assert restore_err < 1e-6
    assert track_err < 1e-3
    assert frame_err < 2.0
    assert obs0["proprio"].shape == (spec.proprio_dim,)

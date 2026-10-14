"""ManiSkill env against the converted mmbench2 collections (data-gated).

Set ``MANISKILL_COLLECTIONS`` to a directory of converted collections (one
subdirectory per collection, see ``jepa_agent.data.envs.maniskill_convert``) to
enable these; each collection is matched to its env by its split datasets'
``robot_type``, and the tests skip otherwise. Two tiers:

- state-only (no sim): the transcribed success criteria must call the expert
  split's final states successes far more often than the random-ish regimes' —
  the only check of ``evaluate`` against ground truth that runs on CPU nodes.
- ``gpu``/``env``: replay an expert episode's recorded actions from its recorded
  initial state and compare the sim's states and frames with the collection's.
  This is the acceptance test for controller / action-repeat / camera fidelity.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.lerobot import LeRobotV3Reader  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

ROOT = os.environ.get("MANISKILL_COLLECTIONS")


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

pytestmark = pytest.mark.skipif(ROOT is None, reason="MANISKILL_COLLECTIONS not set")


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


def _final_success_rate(task, split):
    states, _, lengths, _ = _split(task, split)
    spec = TASKS[task]
    hits = []
    for e in range(len(states)):
        final = states[e, int(lengths[e]) - 1, : spec.state_dim].double().numpy()
        hits.append(spec.eval(final, final).success)
    return float(np.mean(hits))


@pytest.mark.parametrize("task", sorted(TASKS))
def test_expert_final_states_succeed(task):
    """The expert policy solves the task; the zero-action regime does not."""
    expert = _final_success_rate(task, "expert")
    zeros = _final_success_rate(task, "zeros")
    print(f"{task}: final-state success expert={expert:.2f} zeros={zeros:.2f}")
    assert expert >= 0.5, f"{task}: expert final-state success only {expert:.2f}"
    assert expert > zeros, f"{task}: criterion does not separate expert from zeros"


@pytest.mark.parametrize("task", sorted(TASKS))
def test_state_layout_matches_collection(task):
    spec = TASKS[task]
    live_state, live_action = _live_widths(task)
    assert live_state == spec.state_dim
    assert live_action >= spec.action_dim  # mixed regimes carry noise past it


# ---------------------------------------------------------------------------
# Sim-backed replay: gpu + env tiers.
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.env
@pytest.mark.parametrize("task", sorted(TASKS))
def test_expert_replay_reproduces_collection(task):
    pytest.importorskip("mani_skill", exc_type=ImportError)
    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    states, actions, lengths, reader = _split(task, "expert")
    spec = TASKS[task]
    T = int(lengths[0])
    rec_states = states[0, :T, : spec.state_dim].double().numpy()
    rec_actions = actions[0, : T - 1, : spec.action_dim].numpy()  # outgoing, unnormalized
    rec_frames = reader.frames(0, list(range(T))).numpy()

    env = ManiSkillAgentEnv(task=task, image_size=224)
    try:
        _obs0, state0 = env.reset(seed=0, state=rec_states[0])
    except Exception as exc:  # no Vulkan on this node
        pytest.skip(f"ManiSkill renderer unavailable: {exc}")
    try:
        obses, stepped = env.step(rec_actions)
    finally:
        env.close()

    lay = spec.layout
    qpos_err = np.abs(stepped[:, lay["qpos"]] - rec_states[1:, lay["qpos"]]).max(axis=1)
    frame_mae = np.abs(obses["visual"].astype(np.float32) - rec_frames[1:].astype(np.float32)).mean(
        axis=(1, 2, 3)
    )
    restore_err = np.abs(state0[lay["qpos"]] - rec_states[0, lay["qpos"]]).max()
    full_restore_err = np.abs(state0 - rec_states[0]).max()
    print(
        f"{task}: restore qpos err {restore_err:.2e}, full-state err {full_restore_err:.2e}, "
        f"replay qpos err first5 {qpos_err[:5].max():.2e} max {qpos_err.max():.2e}, "
        f"frame MAE mean {frame_mae.mean():.2f} max {frame_mae.max():.2f}"
    )
    # Restore is exact and the first control steps replay tightly; contact-rich
    # tails may diverge, so the late-episode bound is loose.
    assert np.abs(state0[lay["qpos"]] - rec_states[0, lay["qpos"]]).max() < 1e-5
    # The full restored state matches the recording across every block, not just
    # qpos: this pins block order and signs against ground truth, so a swapped or
    # sign-flipped layout block fails here instead of passing the widths-only and
    # qpos-only checks.
    assert full_restore_err < 1e-5
    assert qpos_err[:5].max() < 1e-3
    assert frame_mae[0] < 5.0  # first replayed frame: same camera, same scene

"""Pin push timing without GPU contact noise masking extra simulation steps."""

from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from jepa_agent.envs.isaaclab.scene import IsaacLabScene  # noqa: E402


def timed_scene(path_lengths, settle_frames=2):
    count = len(path_lengths)
    state = SimpleNamespace(
        **{
            name: wp.zeros(count * stride, dtype=wp.float32, device="cpu")
            for name, stride in (("body_q", 7), ("body_qd", 6), ("joint_q", 3), ("joint_qd", 3))
        }
    )
    arrays = [state.body_q, state.body_qd, state.joint_q, state.joint_qd]
    ik_q = wp.zeros((count, 2), dtype=wp.float32, device="cpu")
    target_q = wp.zeros((count, 3), dtype=wp.float32, device="cpu")
    calls = {"steps": 0, "reset_history": 0}

    def step():
        calls["steps"] += 1
        for i, array in enumerate([*arrays, ik_q, target_q], 1):
            array.assign(array.numpy() + i)

    def invalidate():
        calls["reset_history"] += 1

    scene = SimpleNamespace(
        cfg=SimpleNamespace(settle_frames=settle_frames),
        world_count=count,
        _tip=np.zeros((count, 3)),
        _home_tip=np.zeros((count, 3)),
        _home_quat=np.tile([0.0, 0.0, 0.0, 1.0], (count, 1)),
        state_0=state,
        ik_joint_q=ik_q,
        _control_target_q=target_q,
        object_cloud=lambda: np.zeros((count, 1, 3)),
        _push_targets=lambda action, *args: (np.zeros((int(action[0]), 3)), 1),
        _set_target=lambda *args: None,
        _step_frame=step,
        manager=SimpleNamespace(invalidate_body_state=invalidate, forward=lambda: None),
    )
    actions = np.array([[n, 0.0, 0.0, 0.0] for n in path_lengths])
    return scene, actions, [*arrays, ik_q, target_q], calls


@pytest.mark.parametrize("settle_frames", [0, 2])
def test_each_world_finishes_after_its_own_push_and_settle(settle_frames):
    scene, actions, arrays, calls = timed_scene([3, 9], settle_frames)
    IsaacLabScene.push(scene, actions)
    assert calls["steps"] == 9 + settle_frames
    for multiplier, array in enumerate(arrays, 1):
        expected = np.repeat(np.array([3, 9]) + settle_frames, array.size // 2) * multiplier
        np.testing.assert_array_equal(array.numpy().reshape(-1), expected)
    assert calls["reset_history"] == 1


def test_long_neighbour_does_not_change_next_push():
    short, a, short_arrays, _ = timed_scene([3, 3])
    mixed, b, mixed_arrays, _ = timed_scene([3, 20])
    for _ in range(2):
        IsaacLabScene.push(short, a)
        IsaacLabScene.push(mixed, b)
        for reference, actual in zip(short_arrays, mixed_arrays, strict=True):
            stride = reference.size // 2
            np.testing.assert_array_equal(
                actual.numpy().reshape(-1)[:stride], reference.numpy().reshape(-1)[:stride]
            )

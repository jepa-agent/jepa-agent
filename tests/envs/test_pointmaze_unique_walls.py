"""Unique-wall CPU checks and an opt-in cluster render smoke; never run on laptop."""

import colorsys
import os
from contextlib import ExitStack

import numpy as np
import pytest

from jepa_agent.envs.pointmaze.env import (
    EMPTY,
    GOAL,
    MAZE_SPECS,
    WALL,
    PointMazeEnv,
    parse_maze,
)
from jepa_agent.envs.pointmaze.unique_walls import (
    PATTERNS,
    neighboring_faces,
    srgb_to_oklab,
    unique_wall_faces,
    wall_palette,
)


def make_env(stack, **kwargs):
    pytest.importorskip("mujoco")
    env = PointMazeEnv(**kwargs)
    stack.callback(env.close)
    return env


@pytest.mark.parametrize("maze,count", [("u_maze", 16), ("medium", 48)])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_face_assignment(maze, count, seed):
    arr = parse_maze(MAZE_SPECS[maze])
    masks = (arr == WALL, np.isin(arr, (EMPTY, GOAL)))
    faces = unique_wall_faces(*masks, seed)
    assert len(faces) == len({f.appearance for f in faces}) == count
    assert faces == unique_wall_faces(*masks, seed)
    assert faces != unique_wall_faces(*masks, seed + 1)
    # Independently enumerate from walkable cells toward walls (opposite direction).
    expected = set()
    for x, y in np.argwhere(masks[1]):
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            w, h = x + dx, y + dy
            if 0 <= w < arr.shape[0] and 0 <= h < arr.shape[1] and arr[w, h] == WALL:
                expected.add(((w, h), (-dx, -dy)))
    assert {(f.cell, f.normal) for f in faces} == expected
    lab = srgb_to_oklab(wall_palette())
    assert np.all((lab[:, 0] >= 0.52) & (lab[:, 0] <= 0.78))
    for i, face in enumerate(faces):
        c, p, s = face.appearance
        assert 0 <= p < len(PATTERNS)
        assert np.linalg.norm(lab[c] - lab[s]) >= 0.20
        for other in faces[:i]:
            if neighboring_faces(face, other):
                # Greedy choice should give neighbours perceptibly different bases.
                assert np.linalg.norm(lab[c] - lab[other.appearance[0]]) >= 0.10


@pytest.mark.env
@pytest.mark.parametrize("maze,count", [("u_maze", 16), ("medium", 48)])
def test_decal_sets_geometry_and_determinism(maze, count):
    with ExitStack() as stack:
        envs = [
            make_env(
                stack,
                maze_spec=MAZE_SPECS[maze],
                view="egocentric",
                wall_style="unique",
                wall_seed=7,
            )
            for _ in range(2)
        ]
        env = envs[0]
        assert len(env.wall_faces) == count
        for name in ("geom_rgba", "geom_pos", "geom_size", "geom_contype", "geom_conaffinity"):
            np.testing.assert_array_equal(getattr(env.model, name), getattr(envs[1].model, name))
        expected_names = set()
        for face in env.wall_faces:
            base, pattern, second = face.appearance
            axis = 0 if face.normal[0] else 1
            tangent = 1 - axis
            for layer in range(1 + len(PATTERNS[pattern])):
                name = f"{face.name}_{layer}"
                expected_names.add(name)
                geom = env.model.geom(name)
                assert geom.contype[0] == geom.conaffinity[0] == 0
                assert geom.matid[0] == -1
                np.testing.assert_array_equal(
                    geom.rgba,
                    np.array(
                        [*wall_palette()[base if layer == 0 else second], 1], dtype=np.float32
                    ),
                )
                outward = (geom.pos[axis] - face.cell[axis] - 1) * face.normal[axis]
                assert outward - geom.size[axis] > 0.5
                assert outward + geom.size[axis] < 0.503
                assert abs(geom.pos[tangent] - face.cell[tangent] - 1) + geom.size[tangent] <= 0.5
                if layer == 0:
                    assert geom.pos[2] - geom.size[2] == pytest.approx(-0.2)
                    assert geom.pos[2] + geom.size[2] == pytest.approx(1.4)
                    assert geom.size[tangent] == 0.5
        actual_names = {
            env.model.geom(i).name
            for i in range(env.model.ngeom)
            if env.model.geom(i).name.startswith("wall_decal_")
        }
        assert actual_names == expected_names
        assert env.model.ngeom == 2 + 2 * np.count_nonzero(env.maze_arr == WALL) + len(
            expected_names
        )
        assert env.model.site("target_site").rgba[3] == 0
        assert env.model.site("target_site").matid[0] == -1


@pytest.mark.env
@pytest.mark.parametrize("view", ["topdown", "egocentric"])
@pytest.mark.parametrize("style", ["uniform", "sparse", "dense"])
@pytest.mark.parametrize("maze", ["u_maze", "medium"])
def test_legacy_geom_count_and_exact_rgba(view, style, maze):
    """Independent pre-unique colour algorithm, including float32 storage."""
    with ExitStack() as stack:
        reference = make_env(stack, maze_spec=MAZE_SPECS[maze], view=view)
        env = make_env(stack, maze_spec=MAZE_SPECS[maze], view=view, wall_style=style, wall_seed=7)
        cells = np.argwhere(env.maze_arr == WALL)
        assert env.model.ngeom == 2 + len(cells) * (2 if view == "egocentric" else 1)
        expected_rgba = reference.model.geom_rgba.copy()
        expected_matid = reference.model.geom_matid.copy()
        rng = np.random.default_rng(7)
        if style == "sparse":
            walkable = np.argwhere(np.isin(env.maze_arr, (EMPTY, GOAL)))
            cells = np.array([c for c in cells if np.any(np.abs(walkable - c).sum(axis=1) == 1)])
            cells = cells[rng.choice(len(cells), size=env.n_landmarks, replace=False)]
        if style != "uniform":
            for index, (w, h) in enumerate(cells):
                rgb = (
                    colorsys.hsv_to_rgb(index / env.n_landmarks, 0.85, 0.95)
                    if style == "sparse"
                    else rng.uniform(0.15, 0.95, 3)
                )
                names = [f"wall_{w}_{h}"]
                if view == "egocentric":
                    names.append(f"wall_visual_{w}_{h}")
                for name in names:
                    i = env.model.geom(name).id
                    expected_rgba[i] = [*rgb, 1]
                    expected_matid[i] = -1
        np.testing.assert_array_equal(env.model.geom_rgba, expected_rgba)
        np.testing.assert_array_equal(env.model.geom_matid, expected_matid)


@pytest.mark.env
def test_unique_topdown_is_uniform():
    with ExitStack() as stack:
        a, b = [make_env(stack, wall_style=style) for style in ("uniform", "unique")]
        assert not b.wall_faces
        assert a.model.ngeom == b.model.ngeom
        for name in ("geom_rgba", "geom_matid", "geom_pos", "geom_size", "site_rgba", "site_matid"):
            np.testing.assert_array_equal(getattr(a.model, name), getattr(b.model, name))


def contact_signature(env):
    return [
        (env.model.geom(c.geom1).name, env.model.geom(c.geom2).name, c.dist)
        for c in env.data.contact
    ]


@pytest.mark.env
@pytest.mark.parametrize("maze", ["u_maze", "medium"])
@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
def test_unique_physics_contacts_and_rng_equal_uniform(maze, action_mode):
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    pytest.importorskip("mujoco")
    with ExitStack() as stack:
        wrappers = []
        for style in ("uniform", "unique"):
            wrapper = PointMazeAgentEnv(
                maze=maze,
                view="egocentric",
                wall_style=style,
                action_mode=action_mode,
                with_target=True,
            )
            stack.callback(wrapper.close)
            wrappers.append(wrapper)
        a, b = [w.env for w in wrappers]
        for seed in (0, 42):
            starts = [w.sample_random_start_state(seed) for w in wrappers]
            np.testing.assert_array_equal(starts[0], starts[1])
            goals = [w.sample_random_goal_state(seed, starts[0]) for w in wrappers]
            np.testing.assert_array_equal(goals[0], goals[1])
            for env in (a, b):
                env.seed(seed)
            np.testing.assert_array_equal(a.reset()[1], b.reset()[1])
        for name in ("body_mass", "body_inertia", "dof_damping", "actuator_gear"):
            np.testing.assert_array_equal(getattr(a.model, name), getattr(b.model, name))
        # Drive into the outer wall to exercise contacts, then vary the controls.
        for env in (a, b):
            env.set_state(np.array([0.8, 0.8, 0, 0, np.pi]))
        drive = [1, 0] if action_mode == "unicycle" else [-1, 0]
        actions = np.vstack(
            [np.tile(drive, (40, 1)), np.random.default_rng(9).uniform(-1, 1, (60, 2))]
        )
        contacts = 0
        for action in actions:
            ao, ar, ad, _ = a.step(action)
            bo, br, bd, _ = b.step(action)
            np.testing.assert_array_equal(ao["proprio"], bo["proprio"])
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
            assert ar == br and ad == bd
            assert contact_signature(a) == contact_signature(b)
            contacts += a.data.ncon
        assert contacts > 0
        np.testing.assert_array_equal(a.np_random.random(10), b.np_random.random(10))
        np.testing.assert_array_equal(a.random_state.random(10), b.random_state.random(10))


@pytest.mark.env
@pytest.mark.skipif(
    os.environ.get("POINTMAZE_RENDER_SMOKE") != "1",
    reason="opt-in cluster rendering: POINTMAZE_RENDER_SMOKE=1 MUJOCO_GL=egl",
)
@pytest.mark.parametrize("maze_scale", [1.0, 2.0])
def test_unique_render_smoke(maze_scale):
    with ExitStack() as stack:
        env = make_env(
            stack, view="egocentric", wall_style="unique", render_size=224, maze_scale=maze_scale
        )
        env.seed(0)
        env.set_init_state(np.array([0.8 * maze_scale, 0.8 * maze_scale, 0, 0, np.pi]))
        env.reset()
        env.prepare_for_render()
        frame = env._render_frame()
        assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
        assert np.unique(frame.reshape(-1, 3), axis=0).shape[0] > 8

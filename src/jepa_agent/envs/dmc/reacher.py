"""Visual-state goals for ``dm_control``'s ``reacher/hard`` task."""

import numpy as np

from jepa_agent.envs.core import EvalResult
from jepa_agent.envs.dmc.base import DMCVisualGoalEnv, wrapped_angle_delta
from jepa_agent.envs.dmc.spec import (
    FINGERTIP_SUCCESS_DIST,
    JOINT_SUCCESS_DIST,
    LINK_LENGTHS,
    REACHER_HARD,
)


def _mujoco_anchors_at_corner() -> bool:
    """MuJoCo >= 3.12 anchors 2D textures on finite planes at the plane's corner."""
    import mujoco

    return tuple(int(v) for v in mujoco.__version__.split(".")[:2]) >= (3, 12)


def _floor_texels(model) -> tuple[np.ndarray, int, int]:
    """Writable (H, W, C) view of the Reacher floor's RGB texture, with the ground
    geom and material ids. Raises if the floor is no longer a textured, texuniform
    plane, before touching the texture buffer."""
    import mujoco

    ground = int(model.name2id("ground", "geom"))
    material = int(model.geom_matid[ground])
    if material < 0:
        raise RuntimeError("reacher floor is no longer a textured plane")
    tex = int(model.mat_texid[material][int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
    if model.geom_type[ground] != mujoco.mjtGeom.mjGEOM_PLANE or tex < 0:
        raise RuntimeError("reacher floor is no longer a textured plane")
    if not model.mat_texuniform[material]:
        raise RuntimeError("the floor anchor offset assumes a texuniform floor material")
    width, height = int(model.tex_width[tex]), int(model.tex_height[tex])
    channels, start = int(model.tex_nchannel[tex]), int(model.tex_adr[tex])
    texels = model.tex_data[start : start + width * height * channels].reshape(
        height, width, channels
    )
    return texels, ground, material


def _roll_floor_texture(
    texture: np.ndarray, half_sizes: np.ndarray, texrepeat: np.ndarray
) -> np.ndarray:
    """Roll a centered plane texture to its corner anchor, in whole texels.

    ``half_sizes`` and ``texrepeat`` follow plane X, Y. Texture rows follow Y
    and columns follow X. The input texture is not modified.
    """
    # A uniform texture spans 2 / texrepeat world units. The center-to-corner
    # offset is half a texture minus the plane half size in texture units.
    shifts = []
    for size, half, repeat in zip(
        texture.shape[:2], half_sizes[::-1], texrepeat[::-1], strict=True
    ):
        shift = size / 2 - half * size * repeat / 2
        if abs(shift - round(shift)) > 1e-6:
            raise RuntimeError(f"floor texture anchor offset {shift} is not a whole texel")
        shifts.append(round(shift))
    return np.roll(texture, shifts, axis=(0, 1))


def _fingertip_xy(joint_angles: np.ndarray) -> np.ndarray:
    """Planar two-link forward kinematics for the suite reacher."""
    shoulder, wrist = np.asarray(joint_angles, dtype=np.float64)
    return np.array(
        [
            LINK_LENGTHS[0] * np.cos(shoulder) + LINK_LENGTHS[1] * np.cos(shoulder + wrist),
            LINK_LENGTHS[0] * np.sin(shoulder) + LINK_LENGTHS[1] * np.sin(shoulder + wrist),
        ],
        dtype=np.float64,
    )


def _unroll_floor_texture(
    texture: np.ndarray, half_sizes: np.ndarray, texrepeat: np.ndarray
) -> np.ndarray:
    """Inverse of :func:`_roll_floor_texture`: corner anchor back to center."""
    shifts = []
    for size, half, repeat in zip(
        texture.shape[:2], half_sizes[::-1], texrepeat[::-1], strict=True
    ):
        shift = size / 2 - half * size * repeat / 2
        if abs(shift - round(shift)) > 1e-6:
            raise RuntimeError(f"floor texture anchor offset {shift} is not a whole texel")
        shifts.append(-round(shift))
    return np.roll(texture, shifts, axis=(0, 1))


class DMCReacherAgentEnv(DMCVisualGoalEnv):
    """``reacher/hard`` with the native target hidden and arm-pose goals."""

    SPEC = REACHER_HARD

    def __init__(
        self,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
        hide_target: bool = True,
        density_scale: float = 1.0,
        damping_scale: float = 1.0,
        floor_texture_anchor: str = "native",
    ) -> None:
        """``floor_texture_anchor``: ``"native"`` draws the floor as the installed
        MuJoCo does; ``"corner"`` draws it as MuJoCo >= 3.12 does (a uniform floor,
        the frames of the paper's Reacher data) on any version (see
        :meth:`_anchor_floor_texture`); ``"center"`` draws it as MuJoCo before 3.12
        does (a 2x2 checker) on any version (see :meth:`_center_floor_texture`)."""
        if floor_texture_anchor not in ("native", "corner", "center"):
            raise ValueError(
                "floor_texture_anchor must be 'native', 'corner' or 'center', "
                f"got {floor_texture_anchor!r}"
            )
        self.hide_target = bool(hide_target)
        self._target_geom_id = -1
        super().__init__(
            render_size=render_size,
            action_repeat=action_repeat,
            camera_id=camera_id,
            density_scale=density_scale,
            damping_scale=damping_scale,
        )
        self._wrist_joint_id = int(self.env.physics.model.name2id("wrist", "joint"))
        if floor_texture_anchor == "corner":
            self._anchor_floor_texture()
        elif floor_texture_anchor == "center":
            self._center_floor_texture()

    def _anchor_floor_texture(self) -> None:
        """Draw the floor's checker texture anchored at the plane's corner.

        MuJoCo 3.12 anchors 2D textures on finite planes at the plane's corner
        instead of its center (changelog: "textures are now anchored to the
        bottom-left corner instead of the center"). Reacher's 0.6 m floor then
        shows one dark checker cell instead of the 2x2 checker older versions
        draw, a mean difference of about 17/255 per pixel. On an older MuJoCo
        this shifts the texture by the anchor offset so the render matches.
        It edits the model's texture data, so it must run before the first
        render uploads the texture to the GL context.
        """
        if _mujoco_anchors_at_corner():
            return
        model = self.env.physics.model
        texels, ground, material = _floor_texels(model)
        texels[:] = _roll_floor_texture(
            texels, model.geom_size[ground][:2], model.mat_texrepeat[material]
        )

    def _center_floor_texture(self) -> None:
        """Draw the floor as MuJoCo < 3.12 does (texture anchored at the plane's
        center: the 2x2 checker of the LeWM Reacher frames) on MuJoCo >= 3.12, by
        rolling the texture back by the anchor offset. A no-op on older versions."""
        if not _mujoco_anchors_at_corner():
            return
        model = self.env.physics.model
        texels, ground, material = _floor_texels(model)
        texels[:] = _unroll_floor_texture(
            texels, model.geom_size[ground][:2], model.mat_texrepeat[material]
        )

    def _after_reset(self) -> None:
        self._target_geom_id = int(self.env.physics.model.name2id("target", "geom"))
        if self.hide_target:
            self.env.physics.model.geom_rgba[self._target_geom_id] = np.array([0, 0, 0, 0])

    def _sample_pose(self, rng: np.random.RandomState) -> np.ndarray:
        wrist_lo, wrist_hi = self.env.physics.model.jnt_range[self._wrist_joint_id]
        return np.array(
            [
                rng.uniform(-np.pi, np.pi),
                rng.uniform(wrist_lo, wrist_hi),
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return self._sample_pose(np.random.RandomState(seed))

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        del start_state
        rng = np.random.RandomState(seed)
        self._sample_pose(rng)
        return self._sample_pose(rng)

    def evaluate(self, state: np.ndarray, task: object) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal = self._validate_state(np.asarray(task))
        cur = self._validate_state(state)
        angle_delta = wrapped_angle_delta(cur[:2], goal[:2])
        joint_dist = float(np.linalg.norm(angle_delta))
        fingertip_dist = float(np.linalg.norm(_fingertip_xy(cur[:2]) - _fingertip_xy(goal[:2])))
        velocity_dist = float(np.linalg.norm(cur[2:] - goal[2:]))
        state_dist = float(np.linalg.norm(np.concatenate([angle_delta, cur[2:] - goal[2:]])))
        return EvalResult(
            success=joint_dist < JOINT_SUCCESS_DIST and fingertip_dist < FINGERTIP_SUCCESS_DIST,
            metrics={
                "state_dist": state_dist,
                "joint_dist": joint_dist,
                "fingertip_dist": fingertip_dist,
                "velocity_dist": velocity_dist,
            },
        )

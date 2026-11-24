# Point-mass maze, adapted from D4RL's maze2d via DINO-WM (MIT/Apache-2.0),
# ported from mujoco_py + gym to the modern mujoco>=3.2 bindings.
"""A point mass on slide joints in a walled maze, driven by 2-D motor torques.

Top-down physics defaults (timestep, frame_skip, gear, damping, velocity clipping)
match the original point-maze environment. Egocentric unicycle defaults provide
reversible driving with native wall friction and bounded speed. Rendering moves
from mujoco_py to ``mujoco.Renderer`` — pixels may differ slightly from the old
stack, physics does not.
"""

import colorsys
import warnings
from typing import Any, Literal

import numpy as np

from jepa_agent.envs.pointmaze.geometry import MazeGeometry, cell_center
from jepa_agent.envs.pointmaze.unique_walls import WallFace, unique_wall_faces, wall_decals_xml

View = Literal["topdown", "egocentric"]
WallStyle = Literal["uniform", "sparse", "dense", "unique", "landmarks"]
ActionMode = Literal["world", "unicycle"]

WALL = 10
EMPTY = 11
GOAL = 12

LARGE_MAZE = (
    "############\\"
    "#OOOO#OOOOO#\\"
    "#O##O#O#O#O#\\"
    "#OOOOOO#OOO#\\"
    "#O####O###O#\\"
    "#OO#O#OOOOO#\\"
    "##O#O#O#O###\\"
    "#OO#OOO#OGO#\\"
    "############"
)

LARGE_MAZE_EVAL = (
    "############\\"
    "#OO#OOO#OGO#\\"
    "##O###O#O#O#\\"
    "#OO#O#OOOOO#\\"
    "#O##O#OO##O#\\"
    "#OOOOOO#OOO#\\"
    "#O##O#O#O###\\"
    "#OOOO#OOOOO#\\"
    "############"
)

MEDIUM_MAZE = "########\\#OO##OO#\\#OO#OOO#\\##OOO###\\#OO#OOO#\\#O#OO#O#\\#OOO#OG#\\########"

MEDIUM_MAZE_EVAL = "########\\#OOOOOG#\\#O#O##O#\\#OOOO#O#\\###OO###\\#OOOOOO#\\#OO##OO#\\########"

SMALL_MAZE = "######\\#OOOO#\\#O##O#\\#OOOO#\\######"

U_MAZE = "#####\\#GOO#\\###O#\\#OOO#\\#####"

U_MAZE_EVAL = "#####\\#OOG#\\#O###\\#OOO#\\#####"

OPEN = "#######\\#OOOOO#\\#OOGOO#\\#OOOOO#\\#######"

#: preset name -> maze-spec string (config-friendly aliases)
MAZE_SPECS = {
    "u_maze": U_MAZE,
    "u_maze_eval": U_MAZE_EVAL,
    "medium": MEDIUM_MAZE,
    "medium_eval": MEDIUM_MAZE_EVAL,
    "large": LARGE_MAZE,
    "large_eval": LARGE_MAZE_EVAL,
    "small": SMALL_MAZE,
    "open": OPEN,
}

STATE_RANGES = np.array(
    [
        [0.39318362, 3.2198412],  # x
        [0.62660956, 3.2187355],  # y
        [-5.2262554, 5.2262554],  # vx
        [-5.2262554, 5.2262554],  # vy
        [0.90001136, 3.0999563],  # target x
        [0.9000267, 3.0999668],  # target y
    ]
)

OFF_TARGET = np.array([10, 10])


def parse_maze(maze_str: str) -> np.ndarray:
    lines = maze_str.strip().split("\\")
    width, height = len(lines), len(lines[0])
    maze_arr = np.zeros((width, height), dtype=np.int32)
    for w in range(width):
        for h in range(height):
            tile = lines[w][h]
            if tile == "#":
                maze_arr[w][h] = WALL
            elif tile == "G":
                maze_arr[w][h] = GOAL
            elif tile in (" ", "O", "0"):
                maze_arr[w][h] = EMPTY
            else:
                raise ValueError(f"Unknown tile type: {tile}")
    return maze_arr


EGO_ZNEAR = 0.01  # egocentric camera near plane, world units


def point_maze_xml(
    maze_str: str,
    density_scale: float = 1.0,
    damping_scale: float = 1.0,
    maze_scale: float = 1.0,
    motor_gear: float = 100.0,
) -> str:
    """The maze2d MJCF, with dynamics-shift knobs on joint damping / geom density."""
    maze_arr = parse_maze(maze_str)
    walls = []
    width, height = maze_arr.shape
    for w in range(width):
        for h in range(height):
            if maze_arr[w, h] == WALL:
                walls.append(
                    f'    <geom conaffinity="1" type="box" name="wall_{w}_{h}" '
                    f'material="wall" pos="{cell_center(w, maze_scale, 1.0)} '
                    f'{cell_center(h, maze_scale, 1.0)} 0" '
                    f'size="{maze_scale / 2} {maze_scale / 2} 0.2"/>'
                )
    walls_xml = "\n".join(walls)

    return f"""
<mujoco model="point_maze">
  <compiler inertiafromgeom="true" angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" iterations="20" integrator="Euler"/>
  <default>
    <joint damping="{1 * damping_scale}" limited="false"/>
    <geom friction=".5 .1 .1" density="{1000 * density_scale}" margin="0.002"
          condim="1" contype="2" conaffinity="1"/>
  </default>
  <asset>
    <texture type="2d" name="groundplane" builtin="checker" rgb1="0.2 0.3 0.4"
             rgb2="0.1 0.2 0.3" width="100" height="100"/>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1=".4 .6 .8" rgb2="0 0 0"
             width="800" height="800" mark="random" markrgb="1 1 1"/>
    <material name="groundplane" texture="groundplane" texrepeat="20 20"/>
    <material name="wall" rgba=".7 .5 .3 1"/>
    <material name="target" rgba=".6 .3 .3 1"/>
  </asset>
  <visual>
    <headlight ambient=".4 .4 .4" diffuse=".8 .8 .8" specular="0.1 0.1 0.1"/>
    <map znear="0.01"/>
    <quality shadowsize="2048"/>
  </visual>
  <worldbody>
    <geom name="ground" size="40 40 0.25" pos="0 0 -0.1" type="plane"
          contype="1" conaffinity="0" material="groundplane"/>
    <body name="particle" pos="{1.2 * maze_scale} {1.2 * maze_scale} 0">
      <geom name="particle_geom" type="sphere" size="0.1" rgba="0.0 0.0 1.0 0.0" contype="1"/>
      <site name="particle_site" pos="0.0 0.0 0" size="0.2" rgba="0.3 0.6 0.3 1"/>
      <joint name="ball_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="ball_y" type="slide" pos="0 0 0" axis="0 1 0"/>
    </body>
    <site name="target_site" pos="0.0 0.0 0" size="0.2" material="target"/>
{walls_xml}
  </worldbody>
  <actuator>
    <motor joint="ball_x" ctrlrange="-1.0 1.0" ctrllimited="true" gear="{motor_gear}"/>
    <motor joint="ball_y" ctrlrange="-1.0 1.0" ctrllimited="true" gear="{motor_gear}"/>
  </actuator>
</mujoco>
"""


class PointMazeEnv:
    """The raw simulator; wrap with
    :class:`~jepa_agent.envs.pointmaze.wrapper.PointMazeAgentEnv` for the
    :class:`AgentEnv` surface.

    ``return_value='state'`` serves state observations (no GL needed);
    ``prepare_for_render()`` switches to rendered visuals.
    """

    def __init__(
        self,
        maze_spec: str = U_MAZE,
        reward_type: str = "dense",
        reset_target: bool = True,
        return_value: str = "state",  # 'obs' or 'state'
        with_target: bool = False,
        render_size: int = 224,
        density_scale: float = 1.0,
        damping_scale: float | None = None,
        view: View = "topdown",
        wall_style: WallStyle = "uniform",
        wall_seed: int = 0,
        heading_alpha: float = 0.2,
        ego_fovy: float = 120.0,
        ego_cam_height: float = 0.3,
        n_landmarks: int | None = None,
        action_mode: ActionMode | None = None,
        max_turn: float = np.pi / 10,
        lateral_damping: float | None = None,
        agent_radius: float | None = None,
        ego_cam_back: float | None = None,
        maze_scale: float = 1.0,
        forward_only: bool | None = None,
        motor_gear: float | None = None,
        max_speed: float | None = None,
        wall_friction: float | None = None,
        success_radius: float | None = None,
    ) -> None:
        import mujoco

        action_mode = action_mode or ("unicycle" if view == "egocentric" else "world")
        driving = view == "egocentric" and action_mode == "unicycle"
        damping_scale = (20.0 if driving else 1.0) if damping_scale is None else damping_scale
        lateral_damping = (1.0 if driving else 0.5) if lateral_damping is None else lateral_damping
        motor_gear = (200.0 if driving else 100.0) if motor_gear is None else motor_gear
        forward_only = False if forward_only is None else forward_only
        max_speed = 10.0 if driving and max_speed is None else max_speed
        wall_friction = 1.0 if driving and wall_friction is None else wall_friction
        ego_cam_back = (
            (0.10 if view == "egocentric" else 0.0) if ego_cam_back is None else ego_cam_back
        )
        if not np.isfinite(maze_scale) or maze_scale <= 0:
            raise ValueError("maze_scale must be positive and finite")
        for name, value in (
            ("motor_gear", motor_gear),
            ("density_scale", density_scale),
            ("max_speed", max_speed),
            ("success_radius", success_radius),
        ):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if damping_scale < 0 or not np.isfinite(damping_scale):
            raise ValueError("damping_scale must be nonnegative and finite")
        if wall_friction is not None and (not np.isfinite(wall_friction) or wall_friction < 0):
            raise ValueError("wall_friction must be nonnegative and finite")
        if forward_only and not driving:
            raise ValueError("forward_only requires egocentric unicycle")
        self.maze_scale = maze_scale
        self.forward_only, self.max_speed, self.wall_friction = (
            forward_only,
            max_speed,
            wall_friction,
        )
        self.motor_gear, self.damping_scale, self.density_scale = (
            motor_gear,
            damping_scale,
            density_scale,
        )
        self.success_radius = 0.5 * maze_scale if success_radius is None else success_radius
        self.dynamics_version = "ego-driving-v1" if driving else "pointmaze-v1"
        self.action_low = np.array([0.0 if forward_only else -1.0, -1.0])
        self.action_high = np.ones(2)
        self._mujoco = mujoco
        if view not in ("topdown", "egocentric"):
            raise ValueError(f"Unknown view: {view}")
        if wall_style == "landmarks":
            warnings.warn(
                "wall_style='landmarks' is deprecated; use 'dense'",
                DeprecationWarning,
                stacklevel=2,
            )
            wall_style = "dense"
        if wall_style not in ("uniform", "sparse", "dense", "unique"):
            raise ValueError(f"Unknown wall_style: {wall_style}")
        if not 0 < heading_alpha <= 1:
            raise ValueError("heading_alpha must be in (0, 1]")
        if action_mode not in ("world", "unicycle"):
            raise ValueError(f"Unknown action_mode: {action_mode}")
        if action_mode == "unicycle" and view != "egocentric":
            raise ValueError("action_mode=unicycle requires view=egocentric")
        if not np.isfinite(max_turn) or max_turn < 0:
            raise ValueError("max_turn must be nonnegative and finite")
        if not np.isfinite(lateral_damping) or not 0 <= lateral_damping <= 1:
            raise ValueError("lateral_damping must be in [0, 1]")
        self.agent_radius = (
            (0.25 if view == "egocentric" else 0.1) if agent_radius is None else agent_radius
        )
        if not np.isfinite(self.agent_radius) or self.agent_radius <= 0:
            raise ValueError("agent_radius must be positive and finite")
        if view != "egocentric" and self.agent_radius != 0.1:
            raise ValueError("agent_radius != 0.1 requires view=egocentric")
        if not 0 <= ego_cam_back < self.agent_radius:
            raise ValueError("ego_cam_back must satisfy 0 <= ego_cam_back < agent_radius")
        self.ego_cam_back = ego_cam_back
        self.action_mode = action_mode
        self.max_turn, self.lateral_damping = max_turn, lateral_damping
        self.view, self.wall_style = view, wall_style
        self.wall_seed, self.heading_alpha = wall_seed, heading_alpha
        if not np.isfinite(ego_fovy) or not 0 < ego_fovy < 180:
            raise ValueError("ego_fovy must be in (0, 180)")
        if not np.isfinite(ego_cam_height) or ego_cam_height <= 0:
            raise ValueError("ego_cam_height must be positive and finite")
        if n_landmarks is None:
            n_landmarks = 4 if maze_spec in (U_MAZE, U_MAZE_EVAL) else 6
        if isinstance(n_landmarks, bool) or not isinstance(n_landmarks, int) or n_landmarks < 0:
            raise ValueError("n_landmarks must be a nonnegative integer")
        self.ego_fovy, self.ego_cam_height = ego_fovy, ego_cam_height
        self.n_landmarks = n_landmarks
        self.heading = 0.0
        self.heading_velocity = np.zeros(2)
        self.with_target = with_target
        self.reset_target = reset_target
        self.str_maze_spec = maze_spec
        self.maze_arr = parse_maze(maze_spec)
        self.geometry = MazeGeometry(self.maze_arr == WALL, maze_scale, self.agent_radius)
        self.reward_type = reward_type
        self.reset_locations = list(zip(*np.where(self.maze_arr == EMPTY), strict=True))
        self.reset_locations.sort()

        self._target = np.array([0.0, 0.0])
        self.return_value = return_value
        self.render_size = render_size

        xml = point_maze_xml(
            maze_spec,
            density_scale=density_scale,
            damping_scale=damping_scale,
            maze_scale=maze_scale,
            motor_gear=motor_gear,
        )
        if self.agent_radius != 0.1:
            # Change clearance, not motor acceleration: retain the legacy mass
            # instead of letting inertiafromgeom scale it with radius cubed.
            mass = (4 / 3) * np.pi * 0.1**3 * 1000 * density_scale
            xml = xml.replace(
                'name="particle_geom" type="sphere" size="0.1"',
                f'name="particle_geom" type="sphere" size="{self.agent_radius}" mass="{mass}"',
            )
        if view == "egocentric":
            # One full checker repeat per maze unit, independent of plane size.
            xml = xml.replace('rgb1="0.2 0.3 0.4"', 'rgb1="0.34 0.38 0.42"')
            xml = xml.replace('rgb2="0.1 0.2 0.3"', 'rgb2="0.16 0.19 0.22"')
            # The camera rides on the particle; its own marker disc would sit in
            # every frame, so hide it (the site has no physics).
            xml = xml.replace(
                'size="0.2" rgba="0.3 0.6 0.3 1"/>', 'size="0.2" rgba="0.3 0.6 0.3 0"/>'
            )
            xml = xml.replace('texrepeat="20 20"', 'texrepeat="1 1" texuniform="true"')
            # Only visual extensions above the original collision boxes. Keep
            # the particle's mass, wall contacts, and integration unchanged.
            extensions = []
            for w, h in np.argwhere(self.maze_arr == WALL):
                extensions.append(
                    f'<geom name="wall_visual_{w}_{h}" type="box" '
                    f'pos="{cell_center(w, maze_scale, 1.0)} '
                    f'{cell_center(h, maze_scale, 1.0)} 0.8" '
                    f'size="{maze_scale / 2} {maze_scale / 2} 0.6" '
                    'material="wall" contype="0" conaffinity="0"/>'
                )
            xml = xml.replace("</worldbody>", "\n".join(extensions) + "</worldbody>")
            xml = xml.replace(
                f'<body name="particle" pos="{1.2 * maze_scale} {1.2 * maze_scale} 0">',
                f'<body name="particle" pos="{1.2 * maze_scale} {1.2 * maze_scale} 0">'
                f'<camera name="egocentric" pos="0 0 {ego_cam_height}" '
                f'xyaxes="0 -1 0 0 0 1" fovy="{ego_fovy}"/>',
            )
        self.wall_faces: tuple[WallFace, ...] = ()
        if view == "egocentric" and wall_style == "unique":
            self.wall_faces = unique_wall_faces(
                self.maze_arr == WALL, np.isin(self.maze_arr, (EMPTY, GOAL)), wall_seed
            )
            xml = xml.replace(
                "</worldbody>", wall_decals_xml(self.wall_faces, maze_scale) + "</worldbody>"
            )
        if wall_friction is not None:
            pairs = "\n".join(
                f'<pair geom1="particle_geom" geom2="wall_{w}_{h}" condim="3" '
                f'friction="{wall_friction} {wall_friction} 0.1 0.1 0.1"/>'
                for w, h in np.argwhere(self.maze_arr == WALL)
            )
            xml = xml.replace("</mujoco>", f"<contact>{pairs}</contact></mujoco>")
        self.model = mujoco.MjModel.from_xml_string(xml)
        if view == "egocentric":
            # MuJoCo's near plane is relative to the model extent, which grows with
            # maze_scale; with a wide field of view the near plane would then cut
            # through a wall the agent touches. Pin it to 0.01 world units.
            self.model.vis.map.znear = EGO_ZNEAR / self.model.stat.extent
        if wall_style in ("sparse", "dense"):
            # Separate RNG: appearance never consumes the rollout RNG stream.
            rng = np.random.default_rng(wall_seed)
            cells = np.argwhere(self.maze_arr == WALL)
            if wall_style == "sparse":
                width, height = self.maze_arr.shape
                cells = np.array(
                    [
                        (w, h)
                        for w, h in cells
                        if any(
                            0 <= x < width
                            and 0 <= y < height
                            and self.maze_arr[x, y] in (EMPTY, GOAL)
                            for x, y in ((w - 1, h), (w + 1, h), (w, h - 1), (w, h + 1))
                        )
                    ],
                    dtype=int,
                ).reshape(-1, 2)
                if n_landmarks > len(cells):
                    raise ValueError(f"n_landmarks exceeds {len(cells)} eligible wall cells")
                cells = cells[rng.choice(len(cells), size=n_landmarks, replace=False)]
            for index, (w, h) in enumerate(cells):
                # Equally spaced saturated hues: distinct even for custom counts.
                rgb = (
                    colorsys.hsv_to_rgb(index / max(n_landmarks, 1), 0.85, 0.95)
                    if wall_style == "sparse"
                    else rng.uniform(0.15, 0.95, 3)
                )
                rgba = np.r_[rgb, 1.0]
                names = [f"wall_{w}_{h}"]
                if view == "egocentric":
                    names.append(f"wall_visual_{w}_{h}")
                for name in names:
                    geom = self.model.geom(name)
                    geom.matid[:] = -1
                    geom.rgba[:] = rgba
        if view == "egocentric":
            # The goal is given only by the goal frame (the egocentric view at the
            # goal pose), so the target disc is never drawn in egocentric frames.
            target = self.model.site("target_site")
            target.matid[:] = -1
            target.rgba[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 5
        self.init_qvel = np.zeros(self.model.nv)
        self._target_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )
        self._renderer = None
        self._camera: Any = None

        self.goal_locations = list(zip(*np.where(self.maze_arr == GOAL), strict=True))
        if len(self.goal_locations) == 1:
            target = self.goal_locations[0]
            self.set_target(cell_center(target, maze_scale) if view == "egocentric" else target)
        elif len(self.goal_locations) > 1:
            raise ValueError("More than 1 goal specified!")
        else:
            # If no goal, use the first empty tile
            self.set_target(np.array(self.reset_locations[0], dtype=np.float64))
        self.empty_and_goal_locations = self.reset_locations + self.goal_locations

        self.seed()
        self.reset_to_state: np.ndarray | None = None

    @property
    def action_dim(self) -> int:
        return self.model.nu

    # -- state / simulation --------------------------------------------------

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray | None = None) -> None:
        """Set physics coordinates, or restore a complete recorded state.

        The two-argument form retains heading. The one-argument form restores
        column 4 exactly, without deriving it from velocity or sin/cos.
        """
        if qvel is None:
            state = np.asarray(qpos)
            if self.view == "egocentric" and len(state) not in (4, 5, 7, 9):
                raise ValueError("egocentric state must have 4, 5, 7, or 9 columns")
            qpos, qvel = state[:2], state[2:4]
            if self.view == "egocentric":
                self._restore_heading(state)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self._mujoco.mj_forward(self.model, self.data)

    def clip_velocity(self) -> None:
        qvel = np.clip(self.data.qvel, -5.0, 5.0)
        self.set_state(self.data.qpos.copy(), qvel)

    def do_simulation(self, ctrl: np.ndarray, n_frames: int) -> None:
        self.data.ctrl[:] = ctrl
        self._mujoco.mj_step(self.model, self.data, nstep=n_frames)

    def step(self, action: np.ndarray):
        action = np.asarray(action)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("action must be a finite vector of shape (2,)")
        action = np.clip(action, self.action_low, self.action_high)
        if self.action_mode != "unicycle" or self.max_speed is None:
            self.clip_velocity()
        if self.action_mode == "unicycle":
            # One control update per raw env step, inside the collector/planner
            # frameskip loop. Each raw env step integrates five physics ticks.
            heading = self.heading + float(action[1]) * self.max_turn
            self.heading = float(np.pi - (np.pi - heading) % (2 * np.pi))
            forward = np.array([np.cos(self.heading), np.sin(self.heading)])
            self.data.ctrl[:] = float(action[0]) * forward
            lateral = np.array([-forward[1], forward[0]])
            velocity = self.data.qvel.copy()
            velocity -= self.lateral_damping * np.dot(velocity, lateral) * lateral
            if self.forward_only:
                velocity -= min(0.0, float(np.dot(velocity, forward))) * forward
            self.set_state(self.data.qpos.copy(), velocity)
            for _ in range(self.frame_skip):
                if self.max_speed is not None:
                    speed = np.linalg.norm(self.data.qvel)
                    self.data.qvel[:] *= min(1.0, self.max_speed / max(speed, 1e-12))
                self._mujoco.mj_step(self.model, self.data)
                if self.max_speed is not None:
                    speed = np.linalg.norm(self.data.qvel)
                    self.data.qvel[:] *= min(1.0, self.max_speed / max(speed, 1e-12))
        else:
            self.do_simulation(action, self.frame_skip)
            if self.view == "egocentric":
                self._update_heading()
        self.set_marker()
        state = self._get_obs()["proprio"]
        state = np.concatenate([state, self._target]) if self.with_target else state
        if self.reward_type == "sparse":
            reward = (
                1.0 if np.linalg.norm(state[0:2] - self._target) <= self.success_radius else 0.0
            )
        elif self.reward_type == "dense":
            reward = np.exp(-np.linalg.norm(state[0:2] - self._target))
        else:
            raise ValueError(f"Unknown reward type {self.reward_type}")
        done = False
        if self.return_value == "obs":
            ob = {"visual": self._render_frame(), "proprio": state}
        else:
            ob = {"visual": state, "proprio": state}

        info: dict[str, Any] = {
            "state": state,
            "target": self._target,
            "pos_agent": state[:2],
        }
        if self.view == "egocentric":
            info["heading"] = self.heading
        return ob, reward, done, info

    def _get_obs(self) -> dict[str, np.ndarray]:
        state = np.concatenate([self.data.qpos, self.data.qvel]).ravel().astype(np.float32)
        if self.view == "egocentric":
            tail = (
                [np.cos(np.float32(self.heading)), np.sin(np.float32(self.heading))]
                if self.action_mode == "unicycle"
                else self.heading_velocity
            )
            state = np.r_[state, self.heading, tail].astype(np.float32)
        return {"visual": state, "proprio": state}

    def _restore_heading(self, state: np.ndarray) -> None:
        velocity = state[2:4]
        self.heading = (
            float(state[4]) if len(state) >= 5 else float(np.arctan2(velocity[1], velocity[0]))
        )
        if self.action_mode == "world":
            self.heading_velocity = np.array(velocity, dtype=np.float64)
            if len(state) >= 5:
                self.heading_velocity = np.linalg.norm(velocity) * np.array(
                    [np.cos(self.heading), np.sin(self.heading)]
                )
            if len(state) >= 7:
                self.heading_velocity = state[5:7].astype(np.float64).copy()

    def _update_heading(self) -> None:
        """EMA after each env step (five physics ticks); retain heading at rest."""
        velocity = self.data.qvel[:2]
        if np.linalg.norm(velocity) <= 1e-6:
            return
        self.heading_velocity *= 1 - self.heading_alpha
        self.heading_velocity += self.heading_alpha * velocity
        if np.linalg.norm(self.heading_velocity) > 1e-6:
            self.heading = float(np.arctan2(self.heading_velocity[1], self.heading_velocity[0]))

    # -- target marker ---------------------------------------------------------

    def get_target(self) -> np.ndarray:
        return self._target

    def position_is_clear(self, xy: np.ndarray) -> bool:
        """Sphere clearance in qpos coordinates, including a 0.01 reset margin."""
        centers = self.geometry.walls
        delta = np.maximum(np.abs(np.asarray(xy) - centers) - self.maze_scale / 2, 0)
        return bool(np.all(np.linalg.norm(delta, axis=1) >= self.agent_radius + 0.01))

    def clear_sampled_position(self, xy: np.ndarray, rng) -> np.ndarray:
        """Repair sampled positions only for nonlegacy radii; consume no legacy RNG."""
        if self.view == "egocentric":
            return xy if self.geometry.clearance(xy) >= 0.10 else self.geometry.sample(rng)
        if self.agent_radius == 0.1 or self.position_is_clear(xy):
            return xy
        cells = np.argwhere(self.maze_arr != WALL)
        for _ in range(10000):
            candidate = cells[rng.choice(len(cells))] - 0.2 + rng.uniform(-0.49, 0.49, 2)
            if self.position_is_clear(candidate):
                return candidate
        raise ValueError("no free position found for agent_radius with 0.01 clearance")

    def set_target(self, target_location=None) -> None:
        if target_location is None and self.view == "egocentric":
            target_location = self.geometry.sample(self.np_random)
        if target_location is None:
            idx = self.np_random.choice(len(self.empty_and_goal_locations))
            reset_location = np.array(self.empty_and_goal_locations[idx], dtype=np.float64)
            target_location = reset_location + self.np_random.uniform(
                low=-0.1, high=0.1, size=self.model.nq
            )
            target_location = self.clear_sampled_position(target_location, self.np_random)
        self._target = np.asarray(target_location, dtype=np.float64)

    def set_marker(self) -> None:
        if not self.with_target:
            self.set_target(OFF_TARGET)
        self.data.site_xpos[self._target_site_id] = np.array(
            [self._target[0] + 1, self._target[1] + 1, 0.0]
        )

    # -- reset -----------------------------------------------------------------

    def seed(self, seed: int | None = None) -> None:
        if seed is None:
            seed = np.random.randint(0, 25536)  # noqa: NPY002 -- parity with the source env
        self._seed = seed
        self.np_random = np.random.default_rng(seed)
        self.random_state = np.random.RandomState(seed)

    def set_init_state(self, init_state) -> None:
        self.reset_to_state = None if init_state is None else np.asarray(init_state)
        if self.view == "egocentric":
            state = self.reset_to_state
            if state is not None and len(state) not in (4, 5, 7, 9):
                raise ValueError("egocentric state must have 4, 5, 7, or 9 columns")
            self.set_target(state[7:9] if state is not None and len(state) == 9 else None)
            self.set_marker()
            return
        target = self.reset_to_state[-2:] if self.reset_to_state is not None else None
        self.set_target(target)
        self.set_marker()

    def reset(self):
        self._mujoco.mj_resetData(self.model, self.data)
        self.set_init_state(self.reset_to_state)
        state = self.reset_to_state
        if state is None and self.view == "egocentric":
            xy = self.geometry.sample(self.random_state)
            heading = self.random_state.uniform(-np.pi, np.pi)
            state = np.r_[xy, 0.0, 0.0, heading]
        if state is None:
            rs = self.random_state
            state = np.array([rs.uniform(low=low, high=high) for low, high in STATE_RANGES])
            state[:2] = self.clear_sampled_position(state[:2], rs)
        qpos, qvel = state[:2], state[2:4]
        self.set_state(qpos, qvel)
        if self.view == "egocentric":
            recorded = self.reset_to_state
            self._restore_heading(state if recorded is None else recorded)
        self.set_marker()
        obs = self._get_obs()
        if self.return_value == "obs":
            obs["visual"] = self._render_frame()
        state = state[:4] if self.with_target else state
        if self.view == "egocentric":
            state = obs["proprio"].copy()
            if self.with_target:
                state = np.r_[state, self._target].astype(np.float32)
                obs["proprio"] = state
        return obs, state

    # -- rendering ---------------------------------------------------------------

    def prepare_for_render(self) -> None:
        """Switch to rendered visual observations using the configured camera."""
        self.return_value = "obs"
        self._ensure_renderer()

    def _ensure_renderer(self) -> None:
        if self._renderer is not None:
            return
        mujoco = self._mujoco
        self._renderer = mujoco.Renderer(
            self.model, height=self.render_size, width=self.render_size
        )
        if self.view == "egocentric":
            self._camera = "egocentric"
            return
        # mujoco_py parity: the datasets were rendered through
        # MjRenderContextOffscreen's free camera (lookat = median geom position,
        # distance = stat.extent — not mjv_defaultFreeCamera's 1.5x). The median
        # is taken over the static geoms (ground/walls) only, so the camera is
        # identical no matter where the particle happens to be when the renderer
        # is first created.
        mujoco.mj_forward(self.model, self.data)
        static = [
            i for i in range(self.model.ngeom) if "particle" not in (self.model.geom(i).name or "")
        ]
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, camera)
        camera.lookat[:] = np.median(self.data.geom_xpos[static], axis=0)
        camera.distance = self.model.stat.extent
        camera.azimuth, camera.elevation = 90, -90  # top-down, as in the source env
        self._camera = camera

    def _render_frame(self) -> np.ndarray:
        self._ensure_renderer()
        assert self._renderer is not None
        if self.view == "egocentric":
            c, s = np.cos(self.heading), np.sin(self.heading)
            if self.ego_cam_back:
                self.model.camera("egocentric").pos[:2] = -self.ego_cam_back * np.array([c, s])
            # Camera local axes in world coordinates: right, up, backwards.
            rotation = np.array([[s, 0, -c], [-c, 0, -s], [0, 1, 0]], dtype=np.float64)
            self._mujoco.mju_mat2Quat(self.model.camera("egocentric").quat, rotation.ravel())
            # mj_step integrates qpos after its last position update. Refresh
            # only render kinematics so the image matches the *stored* pose.
            self._mujoco.mj_kinematics(self.model, self.data)
            self._mujoco.mj_camlight(self.model, self.data)
            self.set_marker()
        self._renderer.update_scene(self.data, camera=self._camera)
        if self.view == "egocentric":
            return self._renderer.render().copy()
        # [::-1]: mujoco_py returned bottom-up images and the datasets kept that
        # orientation; mujoco.Renderer returns top-down.
        return self._renderer.render()[::-1].copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

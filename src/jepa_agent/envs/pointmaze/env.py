# Point-mass maze, adapted from D4RL's maze2d via DINO-WM (MIT/Apache-2.0),
# ported from mujoco_py + gym to the modern mujoco>=3.2 bindings.
"""A point mass on slide joints in a walled maze, driven by 2-D motor torques.

Physics constants (timestep, frame_skip, gear, damping, velocity clipping) match
the environment the lab's point-maze datasets were collected in. Rendering moves
from mujoco_py to ``mujoco.Renderer`` — pixels may differ slightly from the old
stack, physics does not.
"""

import numpy as np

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


def point_maze_xml(maze_str: str, density_scale: float = 1.0, damping_scale: float = 1.0) -> str:
    """The maze2d MJCF, with dynamics-shift knobs on joint damping / geom density."""
    maze_arr = parse_maze(maze_str)
    walls = []
    width, height = maze_arr.shape
    for w in range(width):
        for h in range(height):
            if maze_arr[w, h] == WALL:
                walls.append(
                    f'    <geom conaffinity="1" type="box" name="wall_{w}_{h}" '
                    f'material="wall" pos="{w + 1.0} {h + 1.0} 0" size="0.5 0.5 0.2"/>'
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
    <body name="particle" pos="1.2 1.2 0">
      <geom name="particle_geom" type="sphere" size="0.1" rgba="0.0 0.0 1.0 0.0" contype="1"/>
      <site name="particle_site" pos="0.0 0.0 0" size="0.2" rgba="0.3 0.6 0.3 1"/>
      <joint name="ball_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="ball_y" type="slide" pos="0 0 0" axis="0 1 0"/>
    </body>
    <site name="target_site" pos="0.0 0.0 0" size="0.2" material="target"/>
{walls_xml}
  </worldbody>
  <actuator>
    <motor joint="ball_x" ctrlrange="-1.0 1.0" ctrllimited="true" gear="100"/>
    <motor joint="ball_y" ctrlrange="-1.0 1.0" ctrllimited="true" gear="100"/>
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
        damping_scale: float = 1.0,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        self.with_target = with_target
        self.reset_target = reset_target
        self.str_maze_spec = maze_spec
        self.maze_arr = parse_maze(maze_spec)
        self.reward_type = reward_type
        self.reset_locations = list(zip(*np.where(self.maze_arr == EMPTY), strict=True))
        self.reset_locations.sort()

        self._target = np.array([0.0, 0.0])
        self.return_value = return_value
        self.render_size = render_size

        xml = point_maze_xml(maze_spec, density_scale=density_scale, damping_scale=damping_scale)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 5
        self.init_qvel = np.zeros(self.model.nv)
        self._target_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )
        self._renderer = None
        self._camera = None

        self.goal_locations = list(zip(*np.where(self.maze_arr == GOAL), strict=True))
        if len(self.goal_locations) == 1:
            self.set_target(self.goal_locations[0])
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

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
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
        action = np.clip(action, -1.0, 1.0)
        self.clip_velocity()
        self.do_simulation(action, self.frame_skip)
        self.set_marker()
        state = self._get_obs()["proprio"]
        state = np.concatenate([state, self._target]) if self.with_target else state
        if self.reward_type == "sparse":
            reward = 1.0 if np.linalg.norm(state[0:2] - self._target) <= 0.5 else 0.0
        elif self.reward_type == "dense":
            reward = np.exp(-np.linalg.norm(state[0:2] - self._target))
        else:
            raise ValueError(f"Unknown reward type {self.reward_type}")
        done = False
        if self.return_value == "obs":
            ob = {"visual": self._render_frame(), "proprio": state}
        else:
            ob = {"visual": state, "proprio": state}

        info = {
            "state": state,
            "target": self._target,
            "pos_agent": state[:2],
        }
        return ob, reward, done, info

    def _get_obs(self) -> dict[str, np.ndarray]:
        state = np.concatenate([self.data.qpos, self.data.qvel]).ravel().astype(np.float32)
        return {"visual": state, "proprio": state}

    # -- target marker ---------------------------------------------------------

    def get_target(self) -> np.ndarray:
        return self._target

    def set_target(self, target_location=None) -> None:
        if target_location is None:
            idx = self.np_random.choice(len(self.empty_and_goal_locations))
            reset_location = np.array(self.empty_and_goal_locations[idx], dtype=np.float64)
            target_location = reset_location + self.np_random.uniform(
                low=-0.1, high=0.1, size=self.model.nq
            )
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
        target = self.reset_to_state[-2:] if self.reset_to_state is not None else None
        self.set_target(target)
        self.set_marker()

    def reset(self):
        self._mujoco.mj_resetData(self.model, self.data)
        self.set_init_state(self.reset_to_state)
        state = self.reset_to_state
        if state is None:
            rs = self.random_state
            state = np.array([rs.uniform(low=low, high=high) for low, high in STATE_RANGES])
        qpos, qvel = state[:2], state[2:4]
        self.set_state(qpos, qvel)
        self.set_marker()
        obs = self._get_obs()
        if self.return_value == "obs":
            obs["visual"] = self._render_frame()
        state = state[:4] if self.with_target else state
        return obs, state

    # -- rendering ---------------------------------------------------------------

    def prepare_for_render(self) -> None:
        """Switch to rendered visual observations (top-down camera)."""
        self.return_value = "obs"
        self._ensure_renderer()

    def _ensure_renderer(self) -> None:
        if self._renderer is not None:
            return
        mujoco = self._mujoco
        self._renderer = mujoco.Renderer(
            self.model, height=self.render_size, width=self.render_size
        )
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
        self._renderer.update_scene(self.data, camera=self._camera)
        # [::-1]: mujoco_py returned bottom-up images and the datasets kept that
        # orientation; mujoco.Renderer returns top-down.
        return self._renderer.render()[::-1].copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

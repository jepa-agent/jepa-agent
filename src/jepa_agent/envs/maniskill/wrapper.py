"""ManiSkill3 tabletop AgentEnv.

Composes a ManiSkill3 (SAPIEN) sim behind :class:`AgentEnv`. Frames stack the RGB of
the named camera :data:`VIEWS` on the channel axis: ``side``, the task's human render
camera (``render_rgb_array``, ``obs_mode="none"``), alone by default, and ``wrist``, a
camera on the gripper (:data:`WRIST_CAMERA`). The state vector, restore, goal
derivation, and success criterion all live on the task object
(:class:`jepa_agent.envs.maniskill.state.ManiSkillTask`), so this wrapper holds only
the sim lifecycle and the AgentEnv surface — no per-task branching. Add a task by
adding a :class:`ManiSkillTask` subclass, not by editing this file.

The sim is constructed lazily on first use: ``evaluate`` is a pure function,
so reward callbacks in dataloader workers never boot SAPIEN or need Vulkan.

Restore semantics: ``reset`` resets the sim, then the task overwrites robot
qpos/qvel and object/goal poses from the state vector, zeroing object velocities.
Object velocities are not part of the observation, so mid-episode states replay
with objects momentarily at rest — an approximation shared with the dataset's own
convention (episodes start at rest).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict
from jepa_agent.envs.maniskill.state import TASKS, ManiSkillTask, as_numpy

#: The camera views a frame can stack, in any order: ``side`` is the task's human render
#: camera (the mmbench2 collections' view), ``wrist`` is :data:`WRIST_CAMERA`.
VIEWS = ("side", "wrist")

#: The wrist camera: the pose of ManiSkill's ``panda_wristcam`` RealSense (``camera_link`` of
#: ``panda_v3.urdf``) on ``panda_hand``, looking along the fingers, with a 90-degree field of
#: view. Only the sensor is mounted: the robot keeps its geometry and dynamics.
WRIST_CAMERA: dict[str, Any] = {
    "mount": "panda_hand",
    "base_xyz": (0.035, 0.0, 0.036),  # panda_hand -> camera_base_link (realsense_joint)
    "base_rpy": (0.0, -1.5707, 3.1415),
    "link_xyz": (0.0, 0.02, 0.0115),  # camera_base_link -> camera_link
    "fov": float(np.pi / 2),
    "near": 0.005,
    "far": 10.0,
}


def wrist_camera_pose() -> Any:
    """:data:`WRIST_CAMERA`'s pose in the mount link's frame, as a ``sapien.Pose``."""
    import sapien
    from transforms3d.euler import euler2quat

    base = sapien.Pose(
        list(WRIST_CAMERA["base_xyz"]), euler2quat(*WRIST_CAMERA["base_rpy"], "sxyz")
    )
    return base * sapien.Pose(list(WRIST_CAMERA["link_xyz"]))


class ManiSkillAgentEnv(AgentEnv):
    """AgentEnv over one ManiSkill3 tabletop task (CPU sim, single scene)."""

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        action_repeat: int = 2,
        max_episode_steps: int = 1000,
        views: Sequence[str] = ("side",),
        hide_goal: bool = False,
    ) -> None:
        """``views`` names the cameras whose RGB every ``visual`` frame stacks on the
        channel axis, in order (:data:`VIEWS`): ``("side", "wrist")`` gives six channels.
        ``hide_goal`` stops rendering the task's goal markers
        (:attr:`ManiSkillTask.goal_markers`) in every view, while restore and success
        still use the goal's position."""
        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self._task: ManiSkillTask = TASKS[task]
        self.image_size = int(image_size)
        # The mmbench2 collections apply each action for 2 control steps (26
        # frames = the 50-step budget / 2); one wrapper step = one dataset
        # frame. Verified by exact replay: dataset actions reproduce the
        # recorded qpos bitwise at repeat 2 (and diverge ~0.1 rad at 1).
        self.action_repeat = int(action_repeat)
        # Planning episodes outrun the task's 50-step RL budget; override it.
        self.max_episode_steps = int(max_episode_steps)
        self.action_dim = self._task.action_dim
        self.views = tuple(views)
        if not self.views or not set(self.views) <= set(VIEWS):
            raise ValueError(f"views must name cameras of {VIEWS}, got {self.views}")
        if len(set(self.views)) != len(self.views):
            raise ValueError(f"views must be distinct, got {self.views}")
        if hide_goal and not self._task.goal_markers:
            raise ValueError(f"{task} declares no goal markers to hide")
        self.hide_goal = bool(hide_goal)
        self._env: Any = None
        self._wrist: Any = None  # the wrist camera, built with the scene
        self._scene: Any = None  # the scene the markers were hidden in and the camera mounts

    # -- sim construction (lazy) ------------------------------------------------

    @property
    def env(self) -> Any:
        if self._env is None:
            import gymnasium
            import mani_skill.envs  # noqa: F401  (registers the task ids)

            import jepa_agent.envs.maniskill.tasks  # noqa: F401  (registers Reach-v1)

            # Frames come from the human render camera (side view, goal sites
            # visible) — the mmbench2 collections were rendered this way, and
            # sensor captures would hide the goal markers the models train on.
            self._env = gymnasium.make(
                self._task.env_id,
                obs_mode="none",
                control_mode=self._task.control_mode,
                render_mode="rgb_array",
                human_render_camera_configs=dict(width=self.image_size, height=self.image_size),
                sim_backend="cpu",
                max_episode_steps=self.max_episode_steps,
            )
            if self._task.model_id is not None:
                # PickSingleYCB-v1 samples its object at (re)configuration; pin
                # the collection's model and rebuild the scene once.
                self._env.unwrapped.all_model_ids = [self._task.model_id]
                self._env.reset(options=dict(reconfigure=True))
            if self.hide_goal:
                self._hide_goal_markers()
            self._scene = self._env.unwrapped.scene
        return self._env

    def _hide_goal_markers(self) -> None:
        """Hiding acts on render bodies only, so physics, the state vector and success
        are untouched. It lasts until the scene is rebuilt, which :meth:`_reset_sim`
        follows (PickSingleYCB rebuilds it on every reset)."""
        base = self._env.unwrapped
        for name in self._task.goal_markers:
            marker = getattr(base, name)
            # ManiSkill re-shows its _hidden_objects for every human-camera render (PickCube
            # registers its goal site there), so take the marker off that list first
            if marker in base._hidden_objects:
                base._hidden_objects.remove(marker)
            marker.hide_visual()

    @property
    def _base(self) -> Any:
        return self.env.unwrapped

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        self._wrist = None
        self._scene = None

    # -- observations -----------------------------------------------------------

    def render_view(self, view: str) -> np.ndarray:
        """Camera ``view``'s RGB ``(H, W, 3)`` of the current sim state."""
        size = self.image_size
        if view == "side":
            return as_numpy(self._base.render_rgb_array()).astype(np.uint8).reshape(size, size, 3)
        if view != "wrist":
            raise ValueError(f"Unknown view {view!r}; known: {VIEWS}")
        if self._wrist is None:
            from mani_skill.sensors.camera import Camera, CameraConfig

            base = self._base
            self._wrist = Camera(
                CameraConfig(
                    uid="jepa_wrist",
                    pose=wrist_camera_pose(),
                    width=size,
                    height=size,
                    fov=WRIST_CAMERA["fov"],
                    near=WRIST_CAMERA["near"],
                    far=WRIST_CAMERA["far"],
                    mount=base.agent.robot.links_map[WRIST_CAMERA["mount"]],
                ),
                base.scene,
            )
        self._base.scene.update_render()
        self._wrist.capture()
        rgb = self._wrist.get_obs(rgb=True, depth=False, position=False, segmentation=False)
        return as_numpy(rgb["rgb"]).astype(np.uint8).reshape(size, size, 3)

    def frame(self) -> np.ndarray:
        """The RGB of every camera in ``views``, stacked on the channel axis."""
        return np.concatenate([self.render_view(view) for view in self.views], axis=-1)

    def _obs_dict(self) -> ObsDict:
        # Proprio mirrors the dataset convention: a zero placeholder (ablated in models).
        return {"visual": self.frame(), "proprio": np.zeros(1, dtype=np.float32)}

    def _reset_sim(self, seed: int) -> None:
        """Reset the sim. A task that rebuilds its scene on reset (PickSingleYCB, one
        environment) gets its goal markers hidden and the wrist camera mounted again on the
        new scene; otherwise the camera would keep capturing the old one."""
        self.env.reset(seed=int(seed))
        if self._base.scene is not self._scene:
            self._scene = self._base.scene
            self._wrist = None
            if self.hide_goal:
                self._hide_goal_markers()

    def restore(self, state: np.ndarray, *, seed: int | None = None) -> None:
        """Put the sim in ``state``, after a reset with ``seed`` when given (an episode's
        first state); renders nothing."""
        if seed is not None:
            self._reset_sim(seed)
        self._task.restore(self._base, np.asarray(state))

    # -- AgentEnv surface ---------------------------------------------------------

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        """The task's own episode initialization for ``seed``."""
        self._reset_sim(seed)
        return self._task.build_state(self._base)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        """A success state of the start's world (its goal marker), at rest."""
        return self._task.goal_from_init(np.asarray(start_state))

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.restore(state, seed=seed)
        return self._obs_dict(), self._task.build_state(self._base)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.task} expects actions (T, {self.action_dim}), got {actions.shape}"
            )
        frames, proprios, states = [], [], []
        for action in actions:
            for _ in range(self.action_repeat):
                self.env.step(action)  # reward / termination stay inside the sim
            frames.append(self.frame())
            proprios.append(np.zeros(1, dtype=np.float32))
            states.append(self._task.build_state(self._base))
        obses: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        return obses, np.stack(states)

    def evaluate(self, state: np.ndarray, task: Any) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        return self._task.eval(np.asarray(task), np.asarray(state))

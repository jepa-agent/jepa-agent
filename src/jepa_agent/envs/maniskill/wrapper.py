"""ManiSkill3 tabletop AgentEnv: PickCube / PokeCube / PushCube.

Composes a ManiSkill3 (SAPIEN) sim behind :class:`BaseEnvWrapper`. Frames come
from the sensor camera in ``obs_mode="rgb"``; the privileged state vector is
built manually from the task's actors so its layout matches the mmbench2
collections exactly (see :mod:`jepa_agent.envs.maniskill.state`).

The sim is constructed lazily on first use: ``eval_state`` is a pure function,
so reward callbacks in dataloader workers never boot SAPIEN or need Vulkan.

Restore semantics: ``_prepare`` resets the sim, then overwrites robot qpos/qvel
and object/goal poses from the state vector, zeroing object velocities. Object
velocities are not part of the observation, so mid-episode states replay with
objects momentarily at rest — an approximation shared with the dataset's own
convention (episodes start at rest).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict
from jepa_agent.envs.maniskill.state import TASKS, TaskSpec


def _np(x: Any) -> np.ndarray:
    """Torch-or-numpy -> numpy, squeezing the sim's leading batch dim of 1."""
    arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


class ManiSkillAgentEnv(BaseEnvWrapper):
    """AgentEnv over one ManiSkill3 tabletop task (CPU sim, single scene)."""

    SUPPORTED_SHIFT_AXES = frozenset()

    def __init__(
        self,
        task: str,
        image_size: int = 224,
        camera: str | None = None,
        max_episode_steps: int = 1000,
        shift: Any = None,
    ) -> None:
        super().__init__(shift)
        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self.spec: TaskSpec = TASKS[task]
        self.image_size = int(image_size)
        self.camera = camera
        # Planning episodes outrun the task's 50-step RL budget; override it.
        self.max_episode_steps = int(max_episode_steps)
        self.action_dim = self.spec.action_dim
        self._env: Any = None

    # -- sim construction (lazy) ------------------------------------------------

    @property
    def env(self) -> Any:
        if self._env is None:
            import gymnasium
            import mani_skill.envs  # noqa: F401  (registers the task ids)

            self._env = gymnasium.make(
                self.spec.env_id,
                obs_mode="rgb",
                control_mode=self.spec.control_mode,
                render_mode="rgb_array",
                sensor_configs=dict(width=self.image_size, height=self.image_size),
                sim_backend="cpu",
                max_episode_steps=self.max_episode_steps,
            )
        return self._env

    @property
    def _base(self) -> Any:
        return self.env.unwrapped

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    # -- state vector <-> sim ---------------------------------------------------

    def _pose7(self, actor: Any) -> np.ndarray:
        return _np(actor.pose.raw_pose).astype(np.float64)

    def _build_state(self) -> np.ndarray:
        base = self._base
        agent = base.agent
        qpos = _np(agent.robot.get_qpos())
        qvel = _np(agent.robot.get_qvel())
        tcp_pose = _np(agent.tcp.pose.raw_pose)
        tcp_p = tcp_pose[:3]
        parts: list[np.ndarray]
        if self.task == "maniskill_pickcube":
            cube = self._pose7(base.cube)
            goal_p = _np(base.goal_site.pose.p)
            grasped = np.array([float(_np(agent.is_grasping(base.cube)))])
            parts = [
                qpos,
                qvel,
                grasped,
                tcp_pose,
                goal_p,
                cube,
                cube[:3] - tcp_p,
                goal_p - cube[:3],
            ]
        elif self.task == "maniskill_pokecube":
            cube = self._pose7(base.cube)
            peg = self._pose7(base.peg)
            goal_region_p = _np(base.goal_region.pose.p)
            peg_head_p = _np(base.peg_head_pos)
            parts = [
                qpos,
                qvel,
                tcp_pose,
                cube,
                peg,
                peg[:3],
                peg[:3] - tcp_p,
                cube[:3] - peg[:3],
                goal_region_p - cube[:3],
                peg_head_p - cube[:3],
            ]
        else:  # maniskill_pushcube
            obj = self._pose7(base.obj)
            goal_p = _np(base.goal_region.pose.p)
            parts = [qpos, qvel, tcp_pose, goal_p, obj]
        state = np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts])
        assert state.shape == (self.spec.state_dim,)
        return state

    def _set_actor(self, actor: Any, pose7: np.ndarray, kinematic: bool = False) -> None:
        import torch
        from mani_skill.utils.structs.pose import Pose

        pose = Pose.create_from_pq(
            p=torch.as_tensor(pose7[:3], dtype=torch.float32)[None],
            q=torch.as_tensor(pose7[3:7], dtype=torch.float32)[None],
        )
        actor.set_pose(pose)
        if not kinematic:
            zeros = torch.zeros(1, 3)
            actor.set_linear_velocity(zeros)
            actor.set_angular_velocity(zeros)

    def _restore_from_state(self, state: np.ndarray) -> None:
        import torch

        base = self._base
        lay = self.spec.layout
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.spec.state_dim,):
            raise ValueError(
                f"{self.task} expects a {self.spec.state_dim}-dim state, got {state.shape}"
            )
        # agent.reset also resets the controller so delta targets track the new pose
        base.agent.reset(torch.as_tensor(state[lay["qpos"]], dtype=torch.float32)[None])
        base.agent.robot.set_qvel(torch.as_tensor(state[lay["qvel"]], dtype=torch.float32)[None])
        if self.task == "maniskill_pickcube":
            self._set_actor(base.cube, state[lay["obj_pose"]])
            goal = np.concatenate([state[lay["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
            self._set_actor(base.goal_site, goal, kinematic=True)
        elif self.task == "maniskill_pokecube":
            self._set_actor(base.cube, state[lay["cube_pose"]])
            self._set_actor(base.peg, state[lay["peg_pose"]])
            cube_p = state[lay["cube_pose"].start : lay["cube_pose"].start + 3]
            region_p = cube_p + state[lay["cube_to_goal_pos"]]
            region_p[2] = 1e-3
            region = np.concatenate([region_p, self._pose7(base.goal_region)[3:7]])
            self._set_actor(base.goal_region, region, kinematic=True)
        else:  # maniskill_pushcube
            self._set_actor(base.obj, state[lay["obj_pose"]])
            region = np.concatenate([state[lay["goal_pos"]], self._pose7(base.goal_region)[3:7]])
            self._set_actor(base.goal_region, region, kinematic=True)

    # -- observations -----------------------------------------------------------

    def _frame_from_obs(self, obs: Mapping[str, Any]) -> np.ndarray:
        sensors = obs["sensor_data"]
        name = self.camera or sorted(sensors)[0]
        return _np(sensors[name]["rgb"]).astype(np.uint8)

    def _obs_dict(self, obs: Mapping[str, Any]) -> ObsDict:
        # Proprio mirrors the dataset convention: a zero placeholder (ablated in models).
        return {"visual": self._frame_from_obs(obs), "proprio": np.zeros(1, dtype=np.float32)}

    # -- AgentEnv surface ---------------------------------------------------------

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        from jepa_agent.envs.maniskill.state import goal_state_from_init

        self.env.reset(seed=int(seed))
        init = self._build_state()
        return init, goal_state_from_init(self.task, init)

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.reset(seed=int(seed))
        self._restore_from_state(np.asarray(init_state))
        obs = self._base.get_obs()
        return self._obs_dict(obs), self._build_state()

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.task} expects actions (T, {self.action_dim}), got {actions.shape}"
            )
        frames, proprios, rewards, dones, states = [], [], [], [], []
        for action in actions:
            obs, reward, terminated, truncated, _info = self.env.step(action)
            frames.append(self._frame_from_obs(obs))
            proprios.append(np.zeros(1, dtype=np.float32))
            rewards.append(float(_np(reward)))
            dones.append(bool(_np(terminated)) or bool(_np(truncated)))
            states.append(self._build_state())
        obses: ObsDict = {"visual": np.stack(frames), "proprio": np.stack(proprios)}
        infos = {"state": np.stack(states)}
        return obses, np.asarray(rewards), np.asarray(dones), infos

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        return self.spec.eval_fn(np.asarray(goal_state), np.asarray(cur_state))

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        if env_info:
            raise NotImplementedError(
                f"{type(self).__name__} has no updatable parameters; got {sorted(env_info)}"
            )

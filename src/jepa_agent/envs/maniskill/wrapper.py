"""ManiSkill3 tabletop AgentEnv: PickCube / PokeCube / PushCube.

Composes a ManiSkill3 (SAPIEN) sim behind :class:`BaseEnvWrapper`. Frames come
from the task's human render camera (``render_rgb_array``, ``obs_mode="none"``);
the privileged state vector is built manually from the task's actors so its
layout matches the mmbench2 collections exactly (see
:mod:`jepa_agent.envs.maniskill.state`).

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
        action_repeat: int = 2,
        max_episode_steps: int = 1000,
        shift: Any = None,
    ) -> None:
        super().__init__(shift)
        if task not in TASKS:
            raise ValueError(f"Unknown ManiSkill task '{task}'. Known: {sorted(TASKS)}")
        self.task = task
        self.spec: TaskSpec = TASKS[task]
        self.image_size = int(image_size)
        # The mmbench2 collections apply each action for 2 control steps (26
        # frames = the 50-step budget / 2); one wrapper step = one dataset
        # frame. Verified by exact replay: dataset actions reproduce the
        # recorded qpos bitwise at repeat 2 (and diverge ~0.1 rad at 1).
        self.action_repeat = int(action_repeat)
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

            import jepa_agent.envs.maniskill.tasks  # noqa: F401  (registers Reach-v1)

            # Frames come from the human render camera (side view, goal sites
            # visible) — the mmbench2 collections were rendered this way, and
            # sensor captures would hide the goal markers the models train on.
            self._env = gymnasium.make(
                self.spec.env_id,
                obs_mode="none",
                control_mode=self.spec.control_mode,
                render_mode="rgb_array",
                human_render_camera_configs=dict(width=self.image_size, height=self.image_size),
                sim_backend="cpu",
                max_episode_steps=self.max_episode_steps,
            )
            if self.spec.model_id is not None:
                # PickSingleYCB-v1 samples its object at (re)configuration; pin
                # the collection's model and rebuild the scene once.
                self._env.unwrapped.all_model_ids = [self.spec.model_id]
                self._env.reset(options=dict(reconfigure=True))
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
                tcp_pose,
                cube,
                peg,
                peg[:3],
                peg[:3] - tcp_p,
                cube[:3] - peg[:3],
                goal_region_p - cube[:3],
                peg_head_p - cube[:3],
            ]
        elif self.task in ("maniskill_pushcube", "maniskill_pullcube"):
            obj = self._pose7(base.obj)
            goal_p = _np(base.goal_region.pose.p)
            parts = [tcp_pose, goal_p, obj]
        elif self.task == "maniskill_pickbanana":
            obj = self._pose7(base.obj)
            goal_p = _np(base.goal_site.pose.p)
            grasped = np.array([float(_np(agent.is_grasping(base.obj)))])
            parts = [
                tcp_pose,
                goal_p,
                grasped,
                goal_p - tcp_p,
                obj,
                obj[:3] - tcp_p,
                goal_p - obj[:3],
            ]
        elif self.task == "maniskill_pullcubetool":
            parts = [tcp_pose, self._pose7(base.cube), self._pose7(base.l_shape_tool)]
        elif self.task == "maniskill_reach":
            goal_p = _np(base.goal_site.pose.p)
            parts = [tcp_pose, goal_p, goal_p - tcp_p]
        else:  # maniskill_stackcube
            a = self._pose7(base.cubeA)
            b = self._pose7(base.cubeB)
            parts = [tcp_pose, a, b, a[:3] - tcp_p, b[:3] - tcp_p, b[:3] - a[:3]]
        state = np.concatenate(
            [np.asarray(p, dtype=np.float64).ravel() for p in [qpos, qvel, *parts]]
        )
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
        elif self.task in ("maniskill_pushcube", "maniskill_pullcube"):
            self._set_actor(base.obj, state[lay["obj_pose"]])
            region = np.concatenate([state[lay["goal_pos"]], self._pose7(base.goal_region)[3:7]])
            self._set_actor(base.goal_region, region, kinematic=True)
        elif self.task == "maniskill_pickbanana":
            self._set_actor(base.obj, state[lay["obj_pose"]])
            goal = np.concatenate([state[lay["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
            self._set_actor(base.goal_site, goal, kinematic=True)
        elif self.task == "maniskill_pullcubetool":
            self._set_actor(base.cube, state[lay["cube_pose"]])
            self._set_actor(base.l_shape_tool, state[lay["tool_pose"]])
        elif self.task == "maniskill_reach":
            goal = np.concatenate([state[lay["goal_pos"]], [1.0, 0.0, 0.0, 0.0]])
            self._set_actor(base.goal_site, goal, kinematic=True)
        else:  # maniskill_stackcube
            self._set_actor(base.cubeA, state[lay["cubeA_pose"]])
            self._set_actor(base.cubeB, state[lay["cubeB_pose"]])

    # -- observations -----------------------------------------------------------

    def _frame(self) -> np.ndarray:
        return _np(self._base.render_rgb_array()).astype(np.uint8)

    def _obs_dict(self) -> ObsDict:
        # Proprio mirrors the dataset convention: a zero placeholder (ablated in models).
        return {"visual": self._frame(), "proprio": np.zeros(1, dtype=np.float32)}

    # -- AgentEnv surface ---------------------------------------------------------

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        from jepa_agent.envs.maniskill.state import goal_state_from_init

        self.env.reset(seed=int(seed))
        init = self._build_state()
        return init, goal_state_from_init(self.task, init)

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        self.env.reset(seed=int(seed))
        self._restore_from_state(np.asarray(init_state))
        return self._obs_dict(), self._build_state()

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
            reward_sum, done = 0.0, False
            for _ in range(self.action_repeat):
                _obs, reward, terminated, truncated, _info = self.env.step(action)
                reward_sum += float(_np(reward))
                done = done or bool(_np(terminated)) or bool(_np(truncated))
            frames.append(self._frame())
            proprios.append(np.zeros(1, dtype=np.float32))
            rewards.append(reward_sum)
            dones.append(done)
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

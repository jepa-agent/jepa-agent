"""ManiSkill3 task variants that exist only in mmbench2's collections.

``Reach-v1`` is adapted from mmbench2 (``src/envs/tasks/maniskill.py``,
Copyright (c) 2026 Nicklas Hansen, MIT License): PickCube-v1 with the cube
removed, the goal site randomized over the cube's spawn volume, and success when
the TCP is within ``goal_thresh`` of it. Importing this module registers the id;
it is imported lazily by the wrapper because it pulls in SAPIEN.
"""

from typing import Any

import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose


@register_env("Reach-v1", max_episode_steps=50)
class ReachEnv(PickCubeEnv):
    """Reach the goal site with the end-effector (no object)."""

    def _load_scene(self, options: dict) -> None:
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.goal_site = actors.build_sphere(
            self.scene,
            radius=self.goal_thresh,
            color=[0, 1, 0, 1],
            name="goal_site",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )
        self._hidden_objects.append(self.goal_site)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            goal_xyz = torch.zeros((b, 3))
            goal_xyz[:, :2] = (
                torch.rand((b, 2)) * self.cube_spawn_half_size * 2 - self.cube_spawn_half_size
            )
            goal_xyz[:, 0] += self.cube_spawn_center[0]
            goal_xyz[:, 1] += self.cube_spawn_center[1]
            goal_xyz[:, 2] = torch.rand(b) * self.max_goal_height
            self.goal_site.set_pose(Pose.create_from_pq(goal_xyz))

    def _get_obs_extra(self, info: dict) -> dict[str, Any]:
        obs = dict(
            tcp_pose=self.agent.tcp_pose.raw_pose,
            goal_pos=self.goal_site.pose.p,
        )
        if "state" in self.obs_mode:
            obs.update(tcp_to_goal_pos=self.goal_site.pose.p - self.agent.tcp_pose.p)
        return obs

    def evaluate(self) -> dict[str, Any]:
        robot_at_goal = (
            torch.linalg.norm(self.goal_site.pose.p - self.agent.tcp_pose.p, axis=1)
            <= self.goal_thresh
        )
        return {"success": robot_at_goal}

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict) -> torch.Tensor:
        tcp_to_goal_dist = torch.linalg.norm(self.goal_site.pose.p - self.agent.tcp_pose.p, axis=1)
        return 5 * (1 + info["success"].float() - torch.tanh(5 * tcp_to_goal_dist))

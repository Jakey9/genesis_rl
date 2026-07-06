"""Lite6 manipulation RL environment for Genesis World.

A gym-style environment that wraps a Lite6 arm (with optional gripper)
in a Genesis scene with parallel GPU environments. Compatible with
RSL-RL's OnPolicyRunner (returns TensorDict observations).

Observation space (22-dim):
    - joint positions  (6,)
    - joint velocities (6,)
    - end-effector position (3,)
    - end-effector orientation (4,) quaternion
    - target position (3,)

Action space:
    - delta joint positions (6,) scaled by action_scale
"""

from __future__ import annotations

import math
from typing import Any

import torch
from tensordict import TensorDict

import genesis as gs
import genesis_lite6
from genesis_lite6.config import (
    ARM_JOINT_NAMES,
    DEFAULT_FORCE_LOWER,
    DEFAULT_FORCE_UPPER,
    DEFAULT_KP,
    DEFAULT_KV,
    EEF_LINK_NAME,
    HOME_QPOS,
)

DEFAULT_ENV_CFG = {
    "num_envs": 1,
    "num_actions": 6,
    "episode_length_s": 10.0,
    "ctrl_dt": 0.02,
    "action_scale": 0.1,
    "with_gripper": False,
    "reset_noise_scale": 0.01,
}

DEFAULT_REWARD_CFG = {
    "reach_target": 1.0,
    "action_penalty": -0.01,
    "velocity_penalty": -0.005,
}


class Lite6Env:
    """Lite6 RL environment with batched GPU simulation.

    Follows the same pattern as Genesis's built-in Go2Env and GraspEnv:
    plain Python class with step() / reset() / get_observations().
    Compatible with RSL-RL's OnPolicyRunner via TensorDict observations.
    """

    def __init__(
        self,
        env_cfg: dict | None = None,
        reward_cfg: dict | None = None,
        show_viewer: bool = False,
    ):
        cfg = {**DEFAULT_ENV_CFG, **(env_cfg or {})}
        rewards = {**DEFAULT_REWARD_CFG, **(reward_cfg or {})}

        self.num_envs = cfg["num_envs"]
        self.num_actions = cfg["num_actions"]
        self.with_gripper = cfg["with_gripper"]
        self.action_scale = cfg["action_scale"]
        self.reset_noise_scale = cfg["reset_noise_scale"]
        self.ctrl_dt = cfg["ctrl_dt"]
        self.episode_length_s = cfg["episode_length_s"]
        self.max_episode_length = math.ceil(self.episode_length_s / self.ctrl_dt)
        self.reward_scales = rewards
        self.device = gs.device

        self._build_scene(cfg, show_viewer)
        self._init_buffers()

    def _build_scene(self, cfg: dict, show_viewer: bool):
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.ctrl_dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                enable_collision=True,
                enable_joint_limit=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.5, -1.5, 1.5),
                camera_lookat=(0.0, 0.0, 0.3),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=[0],
            ),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(gs.morphs.Plane())

        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=genesis_lite6.get_urdf_path(eef="ufgripper" if self.with_gripper else None),
                fixed=True,
            ),
        )

        self.target_entity = self.scene.add_entity(
            gs.morphs.Sphere(
                radius=0.02,
                fixed=True,
            ),
            surface=gs.surfaces.Flat(color=(1.0, 0.2, 0.2, 0.6)),
        )

        self.scene.build(n_envs=self.num_envs)

        self.arm_joint_names = ARM_JOINT_NAMES
        self.motors_dof_idx = [
            self.robot.get_joint(name).dofs_idx_local[0]
            for name in self.arm_joint_names
        ]
        self.ee_link = self.robot.get_link(EEF_LINK_NAME)

        self.robot.set_dofs_kp(kp=DEFAULT_KP, dofs_idx_local=self.motors_dof_idx)
        self.robot.set_dofs_kv(kv=DEFAULT_KV, dofs_idx_local=self.motors_dof_idx)
        self.robot.set_dofs_force_range(
            lower=DEFAULT_FORCE_LOWER,
            upper=DEFAULT_FORCE_UPPER,
            dofs_idx_local=self.motors_dof_idx,
        )

    def _init_buffers(self):
        n = self.num_envs
        self.home_qpos = torch.tensor(HOME_QPOS, dtype=gs.tc_float, device=self.device)
        self.episode_length_buf = torch.zeros(n, dtype=gs.tc_int, device=self.device)
        self.reset_buf = torch.ones(n, dtype=gs.tc_bool, device=self.device)
        self.actions = torch.zeros(n, self.num_actions, dtype=gs.tc_float, device=self.device)
        self.obs_buf = torch.zeros(n, self._obs_dim(), dtype=gs.tc_float, device=self.device)
        self.rew_buf = torch.zeros(n, dtype=gs.tc_float, device=self.device)

        self.target_pos = torch.zeros(n, 3, dtype=gs.tc_float, device=self.device)
        self.extras: dict[str, Any] = {}

        self.episode_sums = {
            "reach_target": torch.zeros(n, dtype=gs.tc_float, device=self.device),
            "action_penalty": torch.zeros(n, dtype=gs.tc_float, device=self.device),
            "velocity_penalty": torch.zeros(n, dtype=gs.tc_float, device=self.device),
        }

    def _obs_dim(self) -> int:
        return 6 + 6 + 3 + 4 + 3  # qpos + qvel + ee_pos + ee_quat + target

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self) -> TensorDict:
        """Reset all environments."""
        self._reset_idx(envs_idx=None)
        self._update_obs()
        return self.get_observations()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.actions = actions.clamp(-1.0, 1.0)

        current_qpos = self.robot.get_dofs_position(self.motors_dof_idx)
        target_qpos = current_qpos + self.actions * self.action_scale
        self.robot.control_dofs_position(target_qpos, self.motors_dof_idx)
        self.scene.step()

        self.episode_length_buf += 1

        self._compute_reward()

        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.extras["time_outs"] = self.reset_buf.to(dtype=gs.tc_float)

        self._reset_idx(self.reset_buf)
        self._update_obs()

        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_idx(self, envs_idx=None):
        noise = torch.randn_like(self.home_qpos) * self.reset_noise_scale
        qpos = self.home_qpos + noise
        self.robot.set_qpos(qpos, envs_idx=envs_idx, zero_velocity=True)

        self._randomize_target(envs_idx)

        # Log episode reward sums before zeroing (for TensorBoard via RSL-RL)
        n_envs = envs_idx.sum() if envs_idx is not None else self.num_envs
        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            if envs_idx is None:
                mean = value.mean()
            else:
                mean = torch.where(n_envs > 0, value[envs_idx].sum() / n_envs, torch.zeros(1, device=self.device))
            self.extras["episode"]["rew_" + key] = mean / self.episode_length_s
            if envs_idx is None:
                value.zero_()
            else:
                value.masked_fill_(envs_idx, 0.0)

        if envs_idx is None:
            self.episode_length_buf.zero_()
            self.actions.zero_()
        else:
            self.episode_length_buf.masked_fill_(envs_idx, 0)
            self.actions.masked_fill_(envs_idx[:, None], 0.0)

    def _randomize_target(self, envs_idx=None):
        n = self.num_envs
        new_target = torch.zeros(n, 3, dtype=gs.tc_float, device=self.device)
        new_target[:, 0] = torch.rand(n, device=self.device) * 0.3 + 0.1
        new_target[:, 1] = torch.rand(n, device=self.device) * 0.4 - 0.2
        new_target[:, 2] = torch.rand(n, device=self.device) * 0.3 + 0.1

        if envs_idx is None:
            self.target_pos = new_target
        else:
            self.target_pos = torch.where(envs_idx[:, None], new_target, self.target_pos)

        self.target_entity.set_pos(self.target_pos)

    def _update_obs(self):
        qpos = self.robot.get_dofs_position(self.motors_dof_idx)
        qvel = self.robot.get_dofs_velocity(self.motors_dof_idx)
        ee_pos = self.ee_link.get_pos()
        ee_quat = self.ee_link.get_quat()

        self.obs_buf = torch.cat([qpos, qvel, ee_pos, ee_quat, self.target_pos], dim=-1)

    def _compute_reward(self):
        ee_pos = self.ee_link.get_pos()

        dist = torch.norm(ee_pos - self.target_pos, dim=-1)
        reach_reward = torch.exp(-10.0 * dist)

        action_penalty = torch.sum(self.actions ** 2, dim=-1)

        qvel = self.robot.get_dofs_velocity(self.motors_dof_idx)
        vel_penalty = torch.sum(qvel ** 2, dim=-1)

        rew_reach = self.reward_scales["reach_target"] * reach_reward
        rew_action = self.reward_scales["action_penalty"] * action_penalty
        rew_vel = self.reward_scales["velocity_penalty"] * vel_penalty

        self.rew_buf = rew_reach + rew_action + rew_vel

        self.episode_sums["reach_target"] += rew_reach
        self.episode_sums["action_penalty"] += rew_action
        self.episode_sums["velocity_penalty"] += rew_vel

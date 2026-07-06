"""Wrapper to load a pre-trained ACT policy from LeRobot for use in Genesis.

This module provides a bridge between a LeRobot ACT checkpoint and the
Genesis RL environment. The loaded policy can be:
  1. Used for rollout evaluation in the Genesis sim
  2. Used as a teacher to warm-start RSL-RL PPO training

Usage:
    policy = ACTPolicy.from_lerobot_checkpoint("/path/to/checkpoint")
    action = policy.predict(obs_tensor)

NOTE: The from_lerobot_checkpoint method must be adapted to your specific
LeRobot version. See the docstring for the expected pattern.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class ACTPolicy(nn.Module):
    """Thin wrapper around a pre-trained ACT policy for Genesis environments."""

    def __init__(self, model: nn.Module, action_dim: int = 6):
        super().__init__()
        self.model = model
        self.action_dim = action_dim

    @classmethod
    def from_lerobot_checkpoint(cls, checkpoint_path: str | Path) -> "ACTPolicy":
        """Load an ACT policy from a LeRobot checkpoint.

        Adapt this method to your specific LeRobot version::

            from lerobot.common.policies.act.modeling_act import ACTPolicy as LRPolicy
            lr_policy = LRPolicy.from_pretrained(checkpoint_path)
            return cls(model=lr_policy, action_dim=6)

        Or for a HuggingFace Hub model::

            from lerobot.common.policies.act.modeling_act import ACTPolicy as LRPolicy
            lr_policy = LRPolicy.from_pretrained("username/my-act-lite6")
            return cls(model=lr_policy, action_dim=6)
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # ----- Replace this block with your actual loading code -----
        raise NotImplementedError(
            "Implement this method for your LeRobot ACT version. "
            "See docstring for example pattern."
        )
        # ------------------------------------------------------------

    def predict(self, obs: torch.Tensor) -> torch.Tensor:
        """Run inference to get actions from observations (no grad).

        Args:
            obs: (batch, obs_dim) observation tensor from Lite6Env.

        Returns:
            (batch, action_dim) action tensor, values in [-1, 1].
        """
        with torch.no_grad():
            raw_action = self.model(obs)
        return raw_action[..., : self.action_dim].clamp(-1.0, 1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass (differentiable, for RL training)."""
        return self.model(obs)[..., : self.action_dim]

    @staticmethod
    def warmstart_runner(runner, env, act_policy: "ACTPolicy", num_steps: int = 24):
        """Pre-fill an RSL-RL runner's rollout buffer with ACT demonstrations.

        This gives the PPO actor a behavioral prior by exposing it to
        expert-quality transitions during the first learning iteration.
        The runner's actor/critic networks are NOT replaced -- only the
        rollout storage is seeded with ACT data.

        Args:
            runner: An rsl_rl.runners.OnPolicyRunner instance (already created).
            env: The Lite6Env instance.
            act_policy: A loaded ACTPolicy on the correct device.
            num_steps: Number of demonstration steps to collect per env.
        """
        obs = env.reset()

        storage = runner.alg.storage
        storage.reset()

        with torch.no_grad():
            for step in range(num_steps):
                actions = act_policy.predict(obs["policy"])
                obs_next, rewards, dones, extras = env.step(actions)

                storage.add_transitions(
                    observations=obs,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                    infos=extras,
                )

                obs = obs_next

        print(f"  Collected {num_steps} warm-start steps across {env.num_envs} envs")

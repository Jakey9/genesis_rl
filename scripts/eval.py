#!/usr/bin/env python3
"""Evaluate a trained RSL-RL policy or ACT checkpoint in Genesis.

Usage:
    # Evaluate RSL-RL checkpoint (latest in log dir)
    python scripts/eval.py -e reach

    # Evaluate a specific checkpoint
    python scripts/eval.py -e reach --ckpt 200

    # Evaluate a LeRobot ACT checkpoint
    python scripts/eval.py -e reach --act-checkpoint /path/to/lerobot/act

    # Random policy baseline
    python scripts/eval.py -e reach --random
"""

import argparse
import pickle
import re
from importlib import metadata
from pathlib import Path

import torch
import yaml

try:
    if int(metadata.version("rsl-rl-lib").split(".")[0]) < 5:
        raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError(
        "Please install 'rsl-rl-lib>=5.0.0': pip install 'rsl-rl-lib>=5.0.0'"
    ) from e

from rsl_rl.runners import OnPolicyRunner

import genesis as gs
from genesis_rl.envs import Lite6Env


def find_latest_checkpoint(log_dir: Path) -> Path:
    """Find the checkpoint with the highest iteration number."""
    ckpt_files = [f for f in log_dir.iterdir() if re.match(r"model_\d+\.pt", f.name)]
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints found in {log_dir}")
    return max(ckpt_files, key=lambda f: int(re.search(r"\d+", f.stem).group()))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Lite6 policy")
    parser.add_argument("-e", "--exp-name", type=str, default="reach")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt", type=int, default=None,
                        help="Checkpoint iteration number (default: latest)")
    parser.add_argument("--act-checkpoint", type=str, default=None,
                        help="Path to LeRobot ACT checkpoint")
    parser.add_argument("--random", action="store_true",
                        help="Use random actions (baseline)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("-v", "--vis", action="store_true", default=True)
    args = parser.parse_args()

    log_dir = Path("logs") / args.exp_name

    # Load config from saved experiment or from file
    if (log_dir / "cfgs.pkl").exists() and args.config is None:
        with open(log_dir / "cfgs.pkl", "rb") as f:
            cfg, train_cfg = pickle.load(f)
        print(f"Loaded config from {log_dir / 'cfgs.pkl'}")
    else:
        config_path = args.config or f"configs/{args.exp_name}.yaml"
        cfg = load_config(config_path)
        from scripts.train import get_train_cfg
        train_cfg = get_train_cfg(args.exp_name, cfg)

    cfg["env"]["num_envs"] = 1

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    env = Lite6Env(
        env_cfg=cfg["env"],
        reward_cfg=cfg["reward"],
        show_viewer=args.vis,
    )

    # Determine policy source
    policy_fn = None

    if args.act_checkpoint:
        from genesis_rl.policies.act_wrapper import ACTPolicy
        act_policy = ACTPolicy.from_lerobot_checkpoint(args.act_checkpoint)
        act_policy = act_policy.to(gs.device).eval()
        policy_fn = lambda obs: act_policy.predict(obs["policy"])
        print(f"Evaluating ACT policy from: {args.act_checkpoint}")

    elif not args.random:
        if args.ckpt is not None:
            ckpt_path = log_dir / f"model_{args.ckpt}.pt"
        else:
            ckpt_path = find_latest_checkpoint(log_dir)

        runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
        runner.load(str(ckpt_path))
        rsl_policy = runner.get_inference_policy(device=gs.device)
        policy_fn = lambda obs: rsl_policy(obs)
        print(f"Evaluating RSL-RL checkpoint: {ckpt_path.name}")

    else:
        print("Evaluating random policy (baseline)")

    # Run evaluation episodes
    total_rewards = []
    total_steps = []

    for ep in range(args.episodes):
        obs = env.reset()
        ep_reward = 0.0
        step = 0

        with torch.no_grad():
            while True:
                if policy_fn is not None:
                    actions = policy_fn(obs)
                else:
                    actions = torch.randn(1, env.num_actions, device=gs.device) * 0.3

                obs, reward, done, extras = env.step(actions)
                ep_reward += reward.item()
                step += 1

                if done.any():
                    break

        total_rewards.append(ep_reward)
        total_steps.append(step)
        print(f"  Episode {ep + 1}/{args.episodes}: {step} steps, reward = {ep_reward:.4f}")

    mean_r = sum(total_rewards) / len(total_rewards)
    mean_s = sum(total_steps) / len(total_steps)
    print(f"\nMean reward: {mean_r:.4f} | Mean steps: {mean_s:.0f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train a Lite6 reaching policy using RSL-RL (PPO).

Usage:
    # Train from scratch
    python scripts/train.py -e reach

    # Train with more envs and iterations
    python scripts/train.py -e reach -B 4096 --max-iterations 1000

    # Resume from checkpoint
    python scripts/train.py -e reach --resume logs/reach/model_200.pt

    # Fine-tune from ACT teacher demonstrations
    python scripts/train.py -e reach --act-checkpoint /path/to/lerobot/act

    # With viewer
    python scripts/train.py -e reach --vis
"""

import argparse
import pickle
from importlib import metadata
from pathlib import Path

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


def get_train_cfg(exp_name: str, cfg: dict) -> dict:
    """Build RSL-RL train config dict from YAML config."""
    train = cfg.get("train", {})
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": train.get("clip_param", 0.2),
            "desired_kl": train.get("desired_kl", 0.01),
            "entropy_coef": train.get("entropy_coef", 0.01),
            "gamma": train.get("gamma", 0.99),
            "lam": train.get("lam", 0.95),
            "learning_rate": train.get("learning_rate", 3e-4),
            "max_grad_norm": train.get("max_grad_norm", 1.0),
            "num_learning_epochs": train.get("num_learning_epochs", 5),
            "num_mini_batches": train.get("num_mini_batches", 4),
            "schedule": train.get("schedule", "adaptive"),
            "use_clipped_value_loss": True,
            "value_loss_coef": train.get("value_loss_coef", 1.0),
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": train.get("actor_hidden_dims", [256, 256, 128]),
            "activation": train.get("actor_activation", "elu"),
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": train.get("init_std", 1.0),
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": train.get("critic_hidden_dims", [256, 256, 128]),
            "activation": train.get("critic_activation", "elu"),
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
        },
        "num_steps_per_env": train.get("num_steps_per_env", 24),
        "save_interval": train.get("save_interval", 100),
        "run_name": exp_name,
        "logger": "tensorboard",
    }


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train Lite6 policy with RSL-RL PPO")
    parser.add_argument("-e", "--exp-name", type=str, default="reach")
    parser.add_argument("--config", type=str, default=None,
                        help="YAML config path (default: configs/<exp-name>.yaml)")
    parser.add_argument("-B", "--num-envs", type=int, default=None,
                        help="Override number of parallel envs")
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to RSL-RL checkpoint to resume from")
    parser.add_argument("--act-checkpoint", type=str, default=None,
                        help="Path to LeRobot ACT checkpoint for demo warm-start")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    config_path = args.config or f"configs/{args.exp_name}.yaml"
    cfg = load_config(config_path)

    if args.num_envs is not None:
        cfg["env"]["num_envs"] = args.num_envs

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed)

    env = Lite6Env(
        env_cfg=cfg["env"],
        reward_cfg=cfg["reward"],
        show_viewer=args.vis,
    )

    train_cfg = get_train_cfg(args.exp_name, cfg)
    log_dir = Path("logs") / args.exp_name
    log_dir.mkdir(parents=True, exist_ok=True)

    with open(log_dir / "cfgs.pkl", "wb") as f:
        pickle.dump((cfg, train_cfg), f)

    print(f"Experiment: {args.exp_name}")
    print(f"Envs: {env.num_envs} | Obs: {env._obs_dim()} | Act: {env.num_actions}")
    print(f"Log dir: {log_dir}")

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    if args.resume:
        print(f"Resuming from: {args.resume}")
        runner.load(args.resume)

    if args.act_checkpoint:
        from genesis_rl.policies.act_wrapper import ACTPolicy
        print(f"Generating warm-start data from ACT: {args.act_checkpoint}")
        act_policy = ACTPolicy.from_lerobot_checkpoint(args.act_checkpoint)
        act_policy = act_policy.to(gs.device).eval()
        ACTPolicy.warmstart_runner(runner, env, act_policy, num_steps=train_cfg["num_steps_per_env"])
        print("Warm-start complete -- starting PPO fine-tuning")

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()

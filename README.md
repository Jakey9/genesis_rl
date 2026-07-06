# Genesis RL

Reinforcement learning fine-tuning for the UFFactory Lite6 robot using [RSL-RL](https://github.com/leggedrobotics/rsl_rl) (PPO) and [Genesis World](https://github.com/Genesis-Embodied-AI/Genesis) GPU simulation. Supports warm-starting from pre-trained [LeRobot](https://github.com/huggingface/lerobot) ACT policies.

## Architecture

```
                             +--------------------+
                             | Pre-trained ACT    |
                             | (LeRobot / HF Hub) |
                             +--------+-----------+
                                      | warm-start rollouts
                                      v
+----------------+    obs/rew/done   +--------------------+    logs      +--------------+
|  Lite6Env      | <--------------> | RSL-RL PPO         | ----------> | TensorBoard  |
| (Genesis GPU)  |     actions      | (OnPolicyRunner)   |             | logs/        |
+----------------+                  +--------------------+             +--------------+
                                            |
                                            v
                                    +---------------+
                                    | Checkpoints   |
                                    | logs/model_N.pt|
                                    +---------------+
```

**Two training modes:**

1. **From scratch** -- train a fresh PPO policy with RSL-RL directly in Genesis
2. **Fine-tune ACT** -- load a pre-trained ACT policy, use it to generate demonstration rollouts that warm-start the PPO buffer, then continue PPO training

## Installation

```bash
# Activate the venv where genesis-world is installed
source /path/to/genesis-venv/bin/activate

# Install genesis_lite6 (robot description)
cd /home/jake.tan/P_PAI/genesis_lite6
uv pip install -e .

# Install genesis_rl with RSL-RL
cd /home/jake.tan/P_PAI/genesis_rl
uv pip install -e ".[rsl]"

# (Optional) Install LeRobot for ACT warm-start
uv pip install -e ".[lerobot]"

# Or install everything
uv pip install -e ".[all]"
```

> **Note:** The RSL-RL package on PyPI is called `rsl-rl-lib` (not `rsl-rl`). Version 5+ is required for TensorDict observation support.

## Quick Start

### Train from scratch

```bash
cd /home/jake.tan/P_PAI/genesis_rl

# Train a reaching policy with 4096 parallel envs for 300 iterations
python scripts/train.py -e reach

# With viewer (slower, for debugging)
python scripts/train.py -e reach -v -B 64

# Customize envs / iterations
python scripts/train.py -e reach -B 8192 --max-iterations 1000
```

Training logs and checkpoints are saved to `logs/<exp-name>/`.

### Monitor training

```bash
tensorboard --logdir logs/
```

### Resume training

```bash
python scripts/train.py -e reach --resume logs/reach/model_200.pt
```

### Evaluate a checkpoint

```bash
# Latest checkpoint (with viewer)
python scripts/eval.py -e reach

# Specific iteration
python scripts/eval.py -e reach --ckpt 200

# Random policy baseline
python scripts/eval.py -e reach --random
```

## Fine-tuning on top of ACT (LeRobot)

The recommended workflow to leverage a pre-trained ACT policy:

### Step 1: Implement the checkpoint loader

Edit `genesis_rl/policies/act_wrapper.py` and fill in `from_lerobot_checkpoint()` for your LeRobot version:

```python
@classmethod
def from_lerobot_checkpoint(cls, checkpoint_path):
    from lerobot.common.policies.act.modeling_act import ACTPolicy as LRPolicy
    lr_policy = LRPolicy.from_pretrained(checkpoint_path)
    return cls(model=lr_policy, action_dim=6)
```

### Step 2: Evaluate ACT in simulation first

```bash
python scripts/eval.py -e reach --act-checkpoint /path/to/lerobot/act
```

### Step 3: Train PPO with ACT warm-start

```bash
python scripts/train.py -e reach --act-checkpoint /path/to/lerobot/act
```

This will:
1. Load the ACT policy
2. Roll it out in the environment to collect demonstration transitions
3. Pre-fill the PPO rollout buffer with these expert transitions
4. Start PPO training with this behavioral prior

### Why demo-guided warm-start?

ACT is a transformer-based policy while RSL-RL uses an MLP actor -- direct weight transfer is not possible. Instead we use the ACT policy as a **teacher**: its rollout data seeds the PPO buffer so the MLP actor sees high-quality transitions from iteration 1.

**Alternative (advanced):** If you first distill ACT into an MLP via behavioral cloning (matching RSL-RL's `[256, 256, 128]` architecture), you can load those weights directly into the runner's actor. This is more complex but gives a stronger initialization.

## Environment API

### `Lite6Env`

| Property | Value |
|----------|-------|
| Observation dim | 22 (qpos + qvel + ee_pos + ee_quat + target_pos) |
| Action dim | 6 (delta joint positions, scaled by `action_scale`) |
| Action range | [-1, 1] (clipped internally) |
| Control | PD position control at 50 Hz (default) |
| Parallel envs | GPU-batched via `scene.build(n_envs=N)` |

### Observation layout

| Index | Dim | Description |
|-------|-----|-------------|
| 0:6 | 6 | Joint positions (joint1..joint6) |
| 6:12 | 6 | Joint velocities |
| 12:15 | 3 | End-effector position (xyz) |
| 15:19 | 4 | End-effector orientation (quaternion) |
| 19:22 | 3 | Target position (xyz) |

### Reward components

| Component | Default weight | Formula |
|-----------|---------------|---------|
| `reach_target` | 1.0 | `exp(-10 * distance_to_target)` |
| `action_penalty` | -0.01 | Sum of squared actions |
| `velocity_penalty` | -0.005 | Sum of squared joint velocities |

### RSL-RL interface

`Lite6Env` is directly compatible with RSL-RL's `OnPolicyRunner` -- no Gym wrapper needed:

- `reset()` returns `TensorDict({"policy": obs_tensor})`
- `step(actions)` returns `(obs_tensordict, rewards, dones, extras)`
- `extras["time_outs"]` -- float tensor of timeout flags (for value bootstrapping)
- `extras["episode"]` -- dict of per-reward-component means (logged to TensorBoard)
- `max_episode_length` -- public attribute read by RSL-RL
- `num_envs`, `num_actions`, `device` -- standard attributes

## Config file reference

Configs live in `configs/` and have three sections:

```yaml
env:
  num_envs: 4096           # Parallel environments
  num_actions: 6           # Action dimensionality
  episode_length_s: 10.0   # Episode duration in seconds
  ctrl_dt: 0.02            # Control timestep (50 Hz)
  action_scale: 0.1        # Maps [-1,1] actions to radians
  with_gripper: false      # Include ufgripper end-effector
  reset_noise_scale: 0.01  # Joint position noise on reset

reward:
  reach_target: 1.0        # Reaching reward weight
  action_penalty: -0.01    # Action regularization
  velocity_penalty: -0.005 # Velocity regularization

train:
  # PPO hyperparameters
  learning_rate: 0.0003
  gamma: 0.99
  lam: 0.95
  clip_param: 0.2
  desired_kl: 0.01
  entropy_coef: 0.01
  num_learning_epochs: 5
  num_mini_batches: 4
  max_grad_norm: 1.0
  schedule: adaptive      # KL-adaptive learning rate

  # Network architecture
  actor_hidden_dims: [256, 256, 128]
  critic_hidden_dims: [256, 256, 128]
  actor_activation: elu
  critic_activation: elu
  init_std: 1.0

  # Rollout
  num_steps_per_env: 24   # Steps per env per iteration
  save_interval: 100      # Save checkpoint every N iterations
```

## Project structure

```
genesis_rl/
  pyproject.toml
  README.md
  genesis_rl/
    __init__.py
    envs/
      __init__.py
      lite6_env.py          # Lite6 RL environment (RSL-RL compatible)
    policies/
      __init__.py            # Exports ACTPolicy
      act_wrapper.py         # LeRobot ACT policy bridge + warm-start
  configs/
    reach.yaml              # Reaching task config
    reach_gripper.yaml      # Reaching task with gripper
  scripts/
    train.py                # RSL-RL PPO training entry point
    eval.py                 # Checkpoint evaluation / visualization
  logs/                     # Created at training time
    <exp-name>/
      model_N.pt            # RSL-RL checkpoints
      events.out.tfevents.* # TensorBoard logs
      cfgs.pkl              # Saved config for reproducibility
```

## Extending with new tasks

To add a new task (e.g., pick-and-place):

1. Create `genesis_rl/envs/lite6_pick_env.py` -- subclass or modify `Lite6Env`
2. Add objects to the scene in `_build_scene()`
3. Define new reward components in `_compute_reward()` and add entries to `episode_sums`
4. Add a config file in `configs/pick.yaml`
5. Export from `genesis_rl/envs/__init__.py`
6. Train: `python scripts/train.py -e pick --config configs/pick.yaml`

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ImportError: rsl-rl` | Install with `pip install 'rsl-rl-lib>=5.0.0'` (note: `rsl-rl-lib`, not `rsl-rl`) |
| `nanobind: leaked N instances!` | Cosmetic Genesis shutdown warning, safe to ignore |
| `CUDA out of memory` | Reduce `num_envs` in your config or CLI (`-B 1024`) |
| `Link not found: link_eef` | Genesis merges fixed links by default -- `genesis_lite6` handles this, make sure it's up to date |
| ACT `NotImplementedError` | You need to fill in `from_lerobot_checkpoint()` in `act_wrapper.py` for your LeRobot version |

# Serial Chain Manipulator Control using Reinforcement Learning

A custom Gym environment for a 7-DOF Kuka iiwa robotic arm trained using PPO (Proximal Policy Optimization) to reach a fixed target position in 3D space, built with PyBullet physics simulation.

Inspired by [IvLabs/Manipulator-Control-using-RL](https://github.com/IvLabs/Manipulator-Control-using-RL).

## Demo of Training Process

![Learning Progress](learning_progress.gif)

## Results

### Reward per Timestep (Testing)
![Reward](plot_reward.png)

### Euclidean Distance to Target
![Distance](plot_distance.png)

## Environment

- **Robot:** Kuka iiwa 7-DOF arm (PyBullet built-in URDF)
- **Observation space (17):** 7 joint positions + 7 joint velocities + 3 target coordinates
- **Action space (7):** Target joint angles [-π, π]
- **Reward:** Negative euclidean distance + velocity penalty when any joint velocity > 3 rad/s
- **Episode length:** 6500 timesteps

## Model 1

- **Algorithm:** PPO (Stable Baselines3)
- **Network:** [512, 512, 256, 128] for both policy and value networks
- **Activation:** ReLU
- **Learning rate:** 0.0001
- **Training steps:** 4M (3M base + 1M with velocity penalty)

## Installation

```bash
conda create -n armrl python=3.9
conda activate armrl
pip install pybullet gymnasium stable-baselines3 matplotlib numpy torch
```

## Usage

Train:
```bash
python train.py
```

Test:
```bash
python test_model.py
```

Plot results:
```bash
python plot_results.py
```

## Project Structure

```
├── envs/
│   └── arm_env.py        # Custom Gym environment
├── train.py              # Training script
├── test_model.py         # Visualisation script
├── plot_results.py       # Generate reward/distance plots
├── make_progress_gif.py  # Generate learning progression GIF
```
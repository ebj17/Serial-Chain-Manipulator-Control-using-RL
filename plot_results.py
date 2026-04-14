from stable_baselines3 import PPO
from envs.arm_env import ArmEnv
import numpy as np
import matplotlib.pyplot as plt
import pybullet as p

env = ArmEnv(random_target=False)
model = PPO.load("ppo_arm_fixed_smooth", env=env)

# Run one episode and log data
obs, _ = env.reset()
rewards = []
distances = []

for step in range(6500):
    action, _ = model.predict(obs)
    obs, reward, done, truncated, _ = env.step(action)
    
    # Get euclidean distance
    end_effector_pos = p.getLinkState(env.arm1, 6)[0]
    distance = np.linalg.norm(np.array(end_effector_pos) - env.target_pos)
    
    rewards.append(reward)
    distances.append(distance)

# Plot 1 - Reward per timestep
plt.figure(figsize=(10, 5))
plt.plot(rewards)
plt.title("Reward per Timestep (Testing)")
plt.xlabel("Timesteps")
plt.ylabel("Reward")
plt.savefig("plot_reward.png")
plt.close()

# Plot 2 - Euclidean distance per timestep
plt.figure(figsize=(10, 5))
plt.plot(distances)
plt.title("Euclidean Distance to Target")
plt.xlabel("Timesteps")
plt.ylabel("Distance (m)")
plt.savefig("plot_distance.png")
plt.close()

print("Plots saved.")
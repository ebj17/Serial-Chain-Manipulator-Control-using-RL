from envs.arm_env import ArmEnv
from stable_baselines3 import PPO
import pybullet as p
import numpy as np
import imageio

checkpoints = [
    ("checkpoints/ppo_random_100000_steps", "100k steps"),
    ("checkpoints/ppo_random_500000_steps", "500k steps"),
    ("checkpoints/ppo_random_1000000_steps", "1M steps"),
    ("checkpoints/ppo_random_2000000_steps", "2M steps"),
    ("checkpoints/ppo_random_3000000_steps", "3M steps"),
    ("ppo_arm_fixed_smooth", "4M steps - best"),
]

frames = []

for ckpt_path, label in checkpoints:
    print(f"Recording {label}...")
    env = ArmEnv(render_mode=None, random_target=False)
    model = PPO.load(ckpt_path, env=env)
    obs, _ = env.reset()

    for step in range(300):
        action, _ = model.predict(obs)
        obs, _, _, _, _ = env.step(action)

        img = p.getCameraImage(
            width=480, height=360,
            viewMatrix=p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=[0, 0, 0.5],
                distance=1.5,
                yaw=45,
                pitch=-30,
                roll=0,
                upAxisIndex=2
            ),
            projectionMatrix=p.computeProjectionMatrixFOV(
                fov=60, aspect=480/360,
                nearVal=0.1, farVal=100
            )
        )
        frame = np.reshape(img[2], (360, 480, 4))[:, :, :3].astype(np.uint8)
        frames.append(frame)

    p.disconnect()

imageio.mimsave("learning_progress.gif", frames, fps=30)
print("GIF saved as learning_progress.gif")
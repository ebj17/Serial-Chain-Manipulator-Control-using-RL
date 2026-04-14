from envs.arm_env import ArmEnv
import time
from stable_baselines3 import PPO

#to add visual sphere over target
import pybullet as p

env = ArmEnv(render_mode="human", random_target=False)

#load the model saved
model = PPO.load("ppo_arm_fixed_smooth", env=env)

observ = env.reset()[0]
p.addUserDebugText("TARGET", [0.6, 0.3, 0.5], textColorRGB=[1,0,0], textSize=1.5)

while True:
    time.sleep(1./5.)
    action , _state = model.predict(observ)             #_state is ignored using _
    observ, reward, done, truncated, _ = env.step(action)

    #Remember truncated is true when max steps are reached 6500 now
    if truncated:
        observ, _ = env.reset()
        p.removeAllUserDebugItems()
        p.addUserDebugText("TARGET", env.target_pos, textColorRGB=[1,0,0], textSize=1.5)

    #print(f"reward: {reward:.3f}")

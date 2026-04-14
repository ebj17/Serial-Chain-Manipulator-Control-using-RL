#Import the envirnoment into the file
#from folder.file import env
from envs.arm_env import ArmEnv 
import time

env = ArmEnv(render_mode="human")

#store first observation and i discarted info variable
state = env.reset()[0]

for i in range(1000):
    #pick random action fitting task space
    action = env.action_space.sample()
    #env.step already returns the correct data type
    obs, reward, done, truncated, _ = env.step(action) #use actual names
    print(f"reward: {reward}")
    if done:
        env.reset()
    time.sleep(5)
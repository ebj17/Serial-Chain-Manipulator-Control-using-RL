from envs.arm_env import ArmEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import torch as th
from stable_baselines3.common.callbacks import CheckpointCallback

#No argument in render_mode makes sure we use direct mode not GUI as the latter slows down trainign
env = Monitor(ArmEnv(random_target=False))

#MlpPolicy is a standard neural network, verbose=1 prints training progress to terminal
#tensorboard_log provides folder to save logs
#PPO is the algorithm (next step after my reinforcement learning course)

#we want a custom NN kwargs means extra configurations to unpack
# policy_kwargs = {
#     "key1": value1,
#     "key2": value2
# }
policy_kwargs = {
    #activation_fn = the non-linear function applied between layers (ReLU
    "activation_fn" : th.nn.ReLU,
    #net_arch = the layer sizes for both networks
    "net_arch" : [dict(pi=[512,512,256,128], vf=[512,512,256,128])]        
    #pi = policy network (actor) - decides what action to take
    #vf = value function network (critic) - estimates how good the current state is
    #[512,512,256,128] = 4 hidden layers getting smaller - forces the network to compress what it learns
}

checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path='./checkpoints/',
    name_prefix='ppo_random'
)

# model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs,  verbose=1,learning_rate=0.0001, tensorboard_log="./logs/", device='cpu')
# #PPO creates two NN one actor and one critic (default arch is 2 hidden layers of 64 neruons)
# #weights are initially random

# #using SB3 library
# #argument is number of times u take step()
# model.learn(3_000_000, progress_bar=True, callback=checkpoint_callback)
# model.save("ppo_arm_fixed_v2")

model = PPO.load("ppo_arm_fixed_smooth", env=env, device='cpu')
model.learn(10_000_000, progress_bar=True, 
            callback=checkpoint_callback,
            reset_num_timesteps=False)
model.save("ppo_arm_fixed_smooth_v3")

#if u want to go from a previous run
# model = PPO.load("ppo_arm1_random", env=env, device='cpu')
# model.learn(10_000_000, progress_bar=True, 
#             callback=checkpoint_callback, 
#             reset_num_timesteps=False)
# model.save("ppo_arm1_random")

print(f"Training Done")
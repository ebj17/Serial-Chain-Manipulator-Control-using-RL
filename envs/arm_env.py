import gymnasium as gym
import pybullet as p
import pybullet_data
import numpy as np

#define a class called ArmEnv that inherits from gym.Env

class ArmEnv(gym.Env):
    #init runs once when u create the environment
    def __init__(self, render_mode=None,  random_target = False):

        self.random_target = random_target

        #first step is to start pybullet (THIS TIME in direct mode not GUI since GUI slows down)
        #render_mode decides whether to use GUI or direct
        #=None means it is optional. if present we do GUI otherwise continue with direct
        if render_mode == "human":
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)

        #Set path to robot, set gravity and load kuka with fixed base
        path = pybullet_data.getDataPath()
        p.setAdditionalSearchPath(path)
        p.setGravity(0,0,-9.81)
        #***This is important. So that the robot doesnt disapear and can be accessed by other methods parse it with self.
        self.arm1 = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

        #NOW IMPORTANT STUFF RELATING TO REINFORCEMENT LEARNING RF

        #Define Action and Observation space
        #For 7DOF robot arm the observation space or what the agent can see will be:
        #7 joint positions (1 per joint), 3 end effector coordinates, 3 target coordinates = 13 total

        #Define Action Space (what the agent can do)
        #7 joint angles to set (1 per joint) - each can move between -pi and pi radians

        #Both spaces use gym.Space.Box which defines continuous range of numbers. it takes 3 argumetns:
        #low = minimum values, high = maximum values, dtype = data type -> our case would be np.float32

        #shape is the total number -> always written as shape=(#,)
        self.action_space = gym.spaces.Box(shape=(7,), low = -np.pi, high = np.pi, dtype = np.float32)
        
        #notice that the range for the observation space is much larger. this is to play it safe and make sure agent sees anything
        self.observation_space = gym.spaces.Box(shape=(17,), low = -10, high = 10, dtype = np.float32)
        #20 observaton space - 7 pos, 7 vel, 3 end effector, 3 target


        #last thing is to store the tarfet position as self.target.pos. we can set it as none now and set the real value in reset() at the start of an episode
        self.target_pos = None
        #reset runs at the start of every episode and that is needed
        #write now it just tells the class that the variable exists but we dont define it

        #length of episode
        self.step_count = 0                 # tracks steps taken in current episode
        self.max_steps = 6500               # episode ends after 2000 steps (IvLabs used 6500, we use 2000 for faster training)
        #if we were using a random target like in the inspiration, we could raise to 6500
        #if we take 100k time steps in model.learn(100k) then 100,000/2000 = 50 episodes total


    def reset(self, seed=None):
        super().reset(seed=seed)   #this is always needed - dont need to understand currently

        self.step_count = 0

        #iterate over each joint and reset that specific joint to angle 0
        for i in range(p.getNumJoints(self.arm1)):
            p.resetJointState(self.arm1, i, 0)

        #simplest problem is to use one fixed target position across episodes. Later we can try random target position
        #additional arguement added to pick between random and fixed target
        if self.random_target == True:
            self.target_pos = np.array([np.random.uniform(-0.8, 0.8),np.random.uniform(-0.8, 0.8), np.random.uniform(0.1, 0.8)])
        else:
            self.target_pos = np.array([0.6, 0.3, 0.5])

        joint_positions = []
        joint_velocities = []
        for i in range(p.getNumJoints(self.arm1)):
            joint_positions.append(p.getJointState(self.arm1, i)[0])  #[0] is joint position in angle, [1] is joint velocity [2] joint reaction froce [3] applied motor torque
            joint_velocities.append(p.getJointState(self.arm1, i)[1]) # 1 is joint velocity
        #combine all three into the observation
        obs = np.concatenate([joint_positions, joint_velocities, self.target_pos])

        #reset() always returns info (dictionary) we can return it empty
        return obs, {} 
    
    def step(self, action):
        
        self.step_count = self.step_count +1
        if self.step_count >= self.max_steps:
            truncated = True
        else:
            truncated = False

        #since action space is a numpy array of 7 float values -> angles found to move by the RL algorithm will be 7 angles in this format
        for i in range(7):
            p.setJointMotorControl2(self.arm1, i, p.POSITION_CONTROL, action[i])
        #move the simulation 1 time step forward
        p.stepSimulation()
        
        #Compute the reward -> In this case we will use a dense reward (-feedback at every position & zero reward at goal)
        #we will use euclidean distance 
        end_effector_pos = p.getLinkState(self.arm1, 6)[0]
        reward1 = np.linalg.norm(end_effector_pos - self.target_pos) * -1

        #Check if episode is done (either goal is reached or episode runs too long = timeout) we only handle succces
        #if distance is less than 5cm it is considered done
        # done = False
        # if reward * -1 <= 0.05:
        #     done = True
        #The code above was my code. here is the simplification

        done = False #do all the steps all length of episode to learn from the whole environment and revent accidentally landing on target with random moevement

        joint_positions = []
        joint_velocities = []
        for i in range(p.getNumJoints(self.arm1)):
            joint_positions.append(p.getJointState(self.arm1, i)[0])  #[0] is joint position in angle, [1] is joint velocity [2] joint reaction froce [3] applied motor torque
            joint_velocities.append(p.getJointState(self.arm1, i)[1]) # 1 is joint velocity
        
        reward2 = 0
        for ang_vel in joint_velocities:
            if abs(ang_vel) > 3:
                reward2 = -1 * abs(reward1)

        # reward2 = 0   
        # for i in range(len(joint_velocities)):
        #     reward2 = reward2 - (abs(joint_velocities[i]) * 0.025)  #0.025 is a scale factor ->increase to make movements smoother /lesss virbration

        #combine both rewards
        reward = reward1 + reward2

        #combine all three into the observation
        obs = np.concatenate([joint_positions, joint_velocities, self.target_pos])

        return obs, reward, done, truncated, {}
    
    def render(self):
        pass


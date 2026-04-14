import pybullet as p
import pybullet_data
import time

#start running visual engine of pybullet
p.connect(p.GUI)

#tell Pybullet where to find urdf files
path = pybullet_data.getDataPath()
p.setAdditionalSearchPath(path)

#define gravity within pybullet
p.setGravity(0,0,-9.81)
#load KukaArm robot
arm1 = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
#useFixedBase=True bolts robot to ground so it wont fall over
print(f"Number of joints in the robot: {p.getNumJoints(arm1)}")

#print the name of each joint in the robot
for i in range(p.getNumJoints(arm1)):
    print(f"Joint {i}: {p.getJointInfo(arm1, i)[1]}")
    #[1] ensures u only print the first info which is joint name

#Get end effector position
#this is very important as reward fucntion will be based on how far this is from target
#p.getLinkState() - takes two arg: robot variable and link index. It returns a lot of data but index [0] is world position in x, y, z
end_effector_pos = p.getLinkState(arm1, 6)[0]
print(f"Coordinate of end effector: {end_effector_pos}")



#Now the last part — we need to keep the window open so it doesn't just flash and close. Without this the script runs instantly and exits.
#Loop running forever
while True: 
    p.stepSimulation()
    time.sleep(1./240.) #sleep for 1/240 seconds to match the simulation step time
    #we want 240 steps per second
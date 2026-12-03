"""Using OpenWAAM from Python instead of a case file."""
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory
from openwaam.robot.kinematics import translate

steel = get_material("ER70S-6")
process = Process(current=164, voltage=17.8, wire_feed_speed=4.0 / 60, travel_speed=0.008)

# 1. bead geometry -> toolpath
bead = BeadModel.from_process(process, aspect_ratio=3.5)
path = Toolpath.wall(length=0.08, n_layers=4, layer_height=bead.layer_height_wall(),
                     travel_speed=process.travel_speed, bead=bead, interpass_dwell=20)

# 2. robot motion (inverse kinematics along the path, joint-limit checks)
arm = get_arm("generic_6r")
traj = plan_robot_motion(plan_tcp_trajectory(path), arm, part_frame=translate(1.0, -0.04, 0.3))
print("robot:", traj.info)

# 3. thermal history of the build, driven by the robot's actual motion
model = ThermalModel(steel, process, traj, bead.width, path.layer_height,
                     ThermalConfig(voxel=1.5e-3, final_cooling=30))
model.run()
print("thermal:", model.summary())

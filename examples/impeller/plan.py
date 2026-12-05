"""Impeller: geometry -> toolpath -> robot motion. Saves plan.npz."""
import numpy as np, time, json, pickle
from openwaam import Process, get_material
from openwaam.parts import Impeller
from openwaam.robot import get_arm
from openwaam.robot.bead import BeadModel
from openwaam.robot.toolpath import Toolpath
from openwaam.robot.trajectory import plan_tcp_trajectory, plan_robot_motion
from openwaam.robot.kinematics import translate

mat = get_material("Ti-6Al-4V")
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
# the current this wire feed draws (wire-melting relation at a 12 mm extension; its constants are for steel wire
# and are used here for titanium as an approximation)
import dataclasses
proc = dataclasses.replace(proc, current=round(float(proc.equilibrium_current(0.012))))
print("current for %.1f m/min of wire: %d A" % (proc.wire_feed_speed * 60, proc.current))
bead = BeadModel.from_process(proc)
lh, so = bead.layer_height_multibead, bead.step_over
print("bead w/h %.2f/%.2f mm  step-over %.2f  layer %.3f mm  power %.0f W  heat input %.0f J/mm" % (
    bead.width*1e3, bead.height*1e3, so*1e3, lh*1e3, proc.power, proc.heat_input*1e-3))
N = 36
imp = Impeller(height=N*lh, blade_thickness=so)
print("volume cm3", {k: round(v*1e6,1) for k,v in imp.volume().items()}, "overhang deg", np.degrees(imp.max_overhang()))
DWELL = float(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 120.0
layers = imp.layers(lh, so)
tp = Toolpath.from_contours(layers, lh, proc.travel_speed, bead, interpass_dwell=DWELL, bead_width=so)
s = tp.summary(); print(s)
print("deposited cm3", tp.deposited_volume(proc.bead_area)*1e6, "mass kg", tp.deposited_volume(proc.bead_area)*mat.rho)
t0=time.time(); traj = plan_tcp_trajectory(tp, ds=2e-3); print("tcp pts", len(traj.t), "dur h", traj.duration/3600, time.time()-t0)
arm = get_arm("abb_irb2600")
FRAME = translate(1.05, 0.0, 0.40)
t0=time.time(); rt = plan_robot_motion(traj, arm, part_frame=FRAME); print("ik s", time.time()-t0)
print(json.dumps(rt.info, indent=1, default=float))
pickle.dump(dict(traj=rt, lh=lh, so=so, imp=imp, proc=proc, frame=FRAME, dwell=DWELL, tp=tp), open("plan.pkl","wb"))
from openwaam.robot.export import to_rapid, to_gcode, to_joint_csv
to_rapid(tp, "impeller.mod", module="Impeller", process=proc, traj=rt, arm=arm, part_frame=FRAME); to_gcode(tp, "impeller.gcode"); to_joint_csv(rt, "impeller_joints.csv", every=10)

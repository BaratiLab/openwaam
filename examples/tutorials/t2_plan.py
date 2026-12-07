"""Tutorial 2. From a shape to a robot program.

    python examples/tutorials/t2_plan.py        (about 30 seconds)
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import ACCENT, COOL, INK, OUT, PROCESS, hub, save
from openwaam.robot import get_arm
from openwaam.robot.export import to_gcode, to_rapid
from openwaam.viz import plot_robot_plan
from openwaam.workflow import plan_build

# 1. the part: any solid on a voxel grid. Here a solid of revolution; VoxelSolid.extrude takes a 2-D mask instead.
part = hub()
print("part:", part.name, "height", part.height, "m, volume", round(part.volume()["total"] * 1e6, 1), "cm3")

# 2. slice it for the bead this process lays, and plan the robot's motion
plan = plan_build(part, PROCESS, arm="abb_irb2600")
s = plan.summary()
print("bead width %.1f mm, layer height %.2f mm, step-over %.1f mm" % (plan.bead.width * 1e3, plan.layer_height * 1e3, plan.step_over * 1e3))
print("layers", s["layers"], "| bead length %.1f m" % s["weld_length"], "| arc time %.0f min" % (s["arc_time"] / 60))
print("robot:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["robot"].items()})

# 3. write the programs
to_rapid(plan.toolpath, os.path.join(OUT, "hub.mod"), module="Hub", process=PROCESS)
to_gcode(plan.toolpath, os.path.join(OUT, "hub.gcode"))

# ---- pictures ----
occ = part.occ; h = part.h * 1e3
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
sec = occ[:, occ.shape[1] // 2, :].T
ax[0].imshow(sec, origin="lower", cmap="Greys", vmax=1.6, extent=[0, occ.shape[0] * h, 0, occ.shape[2] * h], aspect="equal")
ax[0].set(title="The part, cut through its axis", xlabel="mm", ylabel="height, mm")
top = occ[:, :, 2].T
ax[1].imshow(top, origin="lower", cmap="Greys", vmax=1.6, extent=[0, occ.shape[0] * h, 0, occ.shape[1] * h], aspect="equal")
ax[1].set(title="Seen from above (flange)", xlabel="mm", ylabel="mm")
save(fig, "t2_part.png")

welds = plan.toolpath.welds
layers = sorted({w.layer for w in welds})
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
for a, k, name in ((ax[0], layers[1], "a flange layer"), (ax[1], layers[-2], "a hub layer")):
    for w in welds:
        if w.layer == k:
            a.plot([w.p0[0] * 1e3, w.p1[0] * 1e3], [w.p0[1] * 1e3, w.p1[1] * 1e3], color=ACCENT, lw=1.2)
    a.set_aspect("equal"); a.set(title=f"Layer {k + 1}: {name}", xlabel="mm", ylabel="mm")
zs = np.array([[w.p0[2], w.p1[2]] for w in welds]) * 1e3; xs = np.array([[w.p0[0], w.p1[0]] for w in welds]) * 1e3
for x_, z_ in zip(xs[::3], zs[::3]):
    ax[2].plot(x_, z_, color=COOL, lw=0.6)
ax[2].set(title=f"All {len(layers)} layers from the side", xlabel="mm", ylabel="height, mm")
save(fig, "t2_toolpath.png")

plot_robot_plan(plan.trajectory, get_arm("abb_irb2600"), os.path.join(os.path.dirname(__file__), "..", "..", "docs", "images", "tutorials", "t2_robot.png"),
                part_frame=plan.part_frame, title="ABB IRB 2600 laying the hub")
print("wrote docs/images/tutorials/t2_robot.png")
print("".join(open(os.path.join(OUT, "hub.mod")).readlines()[:14]))

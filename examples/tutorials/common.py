"""Shared by the tutorial scripts: the example part, the process, the figure style, and the build simulation."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from openwaam import Process
from openwaam.solids import VoxelSolid

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "..", "docs", "images", "tutorials")       # where the documentation pictures go
OUT = os.path.join(HERE, "out")                                          # scratch: programs, records, cached runs
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 160,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "figure.facecolor": "white"})
INK, ACCENT, COOL, WARM = "#1f2933", "#c2410c", "#2563eb", "#f59e0b"

MATERIAL = "ER70S-6"
PROCESS = Process(current=164, voltage=17.8, wire_feed_speed=4.0 / 60, wire_diameter=1.2e-3, travel_speed=0.006)


def hub():
    """The part used in tutorials 2 to 5: a 120 mm flange, 12 mm thick, carrying a 70 mm hub 48 mm tall with a 30 mm bore."""
    z = np.array([0.0, 0.012, 0.012, 0.060]); r_out = np.array([0.060, 0.060, 0.035, 0.035]); r_in = np.full(4, 0.015)
    return VoxelSolid.revolve(z, r_out, r_in, h=1.5e-3, name="flanged hub")


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print("wrote", os.path.relpath(path, os.path.join(HERE, "..", "..")))


def simulated_build():
    """Plan and simulate the hub build (about 2 minutes). Returns the BuildPlan and the finished ThermalModel."""
    from openwaam.workflow import plan_build, thermal_history
    plan = plan_build(hub(), PROCESS, arm="abb_irb2600")
    model = thermal_history(plan, MATERIAL, voxel=3e-3, interpass_temperature=473.15)
    return plan, model

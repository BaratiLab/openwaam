"""Tutorial 1. Your first bead: the melt-pool model.

    python examples/tutorials/t1_bead.py        (under a minute; a coarse 0.5 mm grid so that it is quick)
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import ACCENT, COOL, FIG, INK, MATERIAL, PROCESS, save
from openwaam import get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim
from openwaam.viz import plot_meltpool

steel = get_material(MATERIAL)
print(steel.name, "melts between %.0f and %.0f C" % (steel.T_solidus - 273.15, steel.T_liquidus - 273.15))
print("arc power %.0f W, wire feed %.1f m/min, travel %.0f mm/s" % (PROCESS.current * PROCESS.voltage, PROCESS.wire_feed_speed * 60, PROCESS.travel_speed * 1e3))

# a block of metal 24 x 10 x 9 mm (half of it: the bead is symmetric), the top 4 mm of which is plate
cfg = MeltPoolConfig(lx=24e-3, ly=5e-3, lz=9e-3, h=0.5e-3, substrate_thickness=4e-3, torch_x0=4e-3)
sim = MeltPoolSim(steel, PROCESS, cfg)
history = []
sim.run(1.5, callback=lambda s: history.append((s.t, s.pool_dimensions(), s.diagnostics()["Tmax"])), callback_dt=0.05)

bead = sim.bead_metrics()
pool = sim.pool_dimensions()
print("bead: width %.1f mm, height %.1f mm, penetration %.2f mm" % (bead["width"] * 1e3, bead["height"] * 1e3, bead["penetration"] * 1e3))
print("pool at the end: %.1f mm long, %.1f mm wide, %.1f mm deep" % tuple(pool[k] * 1e3 for k in ("length", "width", "depth")))

plot_meltpool(sim, os.path.join(FIG, "t1_meltpool.png"), title="One bead of ER70S-6 after 1.5 s")
print("wrote docs/images/tutorials/t1_meltpool.png")

t = np.array([h[0] for h in history])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
for key, c in (("length", ACCENT), ("width", COOL), ("depth", INK)):
    ax[0].plot(t, [h[1][key] * 1e3 for h in history], color=c, label=key)
ax[0].set(title="Pool size (still growing at 1.5 s)", xlabel="time, s", ylabel="mm"); ax[0].legend(frameon=False)
ax[1].plot(t, np.array([h[2] for h in history]) - 273.15, color=ACCENT)
ax[1].axhline(steel.T_boil - 273.15, color=INK, ls="--", lw=1); ax[1].text(t[-1], steel.T_boil - 273.15 - 60, "boils", ha="right", va="top")
ax[1].set(title="Hottest metal", xlabel="time, s", ylabel="°C")
save(fig, "t1_history.png")

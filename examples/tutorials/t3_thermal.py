"""Tutorial 3. Simulate the build: temperatures, waiting between layers, cooling.

    python examples/tutorials/t3_thermal.py        (about 2 minutes)
"""
import numpy as np
import matplotlib.pyplot as plt

from common import ACCENT, COOL, INK, WARM, save, simulated_build

plan, model = simulated_build()            # plan_build(...) then thermal_history(plan, "ER70S-6", voxel=3e-3, interpass_temperature=473.15)
s = model.summary()
waits = s["interpass_wait"]
print("grid", s["grid"], "voxel %.1f mm" % (s["voxel"][0] * 1e3))
print("build time %.0f min, of which waiting for the interpass temperature %.0f min" % ((model.t - model.cfg.final_cooling) / 60, s["total_interpass_wait"] / 60))
print("hottest metal %.0f C; median cooling time through the window %.1f s" % (s["peak_temperature"] - 273.15, s["cooling_time_median"]))

f = model.fields()
x, y, z = f["x"] * 1e3, f["y"] * 1e3, f["z"] * 1e3
j = len(y) // 2
ext = [x[0], x[-1], z[0], z[-1]]
born = f["born"][:, j, :].T

# 1. what the model keeps for every voxel
fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), constrained_layout=True)
maps = (("Peak temperature, °C", f["peak_temperature"][:, j, :].T - 273.15, "inferno", None),
        ("Layer in which the metal was laid", np.where(born, f["layer"][:, j, :].T + 1.0, np.nan), "viridis", None),
        ("Metal below when the bead lands, °C", np.where(born, f["landing_temperature"][:, j, :].T - 273.15, np.nan), "magma", None))
for a, (title, img, cmap, _) in zip(ax, maps):
    im = a.imshow(img, origin="lower", extent=ext, cmap=cmap, aspect="equal")
    a.set(title=title, xlabel="mm", ylabel="height, mm", xlim=(-66, 66)); fig.colorbar(im, ax=a, shrink=0.9)
save(fig, "t3_maps.png")

# 2. waiting between layers
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
k = np.array(sorted(waits)); w = np.array([waits[i] for i in k])
ax[0].bar(k + 1, w / 60, color=COOL)
ax[0].set(title="Wait before each layer (limit 200 °C)", xlabel="layer", ylabel="minutes")
ip = s["interpass_temperature"]; kk = np.array(sorted(ip))
ax[1].plot(kk + 1, np.array([ip[i] for i in kk]) - 273.15, "o-", color=ACCENT, ms=4)
ax[1].axhline(200, color=INK, lw=1, ls="--"); ax[1].text(kk[-1] + 1, 205, "limit", ha="right", va="bottom")
ax[1].set(title="Temperature when the next layer starts", xlabel="layer", ylabel="°C")
save(fig, "t3_interpass.png")

# 3. the hottest point and the model's own pool through the build
h = model.history; t = np.array(h["t"]) / 60
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True)
ax[0].plot(t, np.array(h["Tmax"]) - 273.15, color=ACCENT, lw=0.6)
ax[0].axhline(model.mat.T_liquidus - 273.15, color=INK, lw=1, ls="--"); ax[0].text(t[-1], model.mat.T_liquidus - 273.15 + 40, "melts", ha="right")
ax[0].set(title="Hottest metal in the part", xlabel="time, minutes", ylabel="°C")
pv = np.array(h["pool_volume"]) * 1e9
ax[1].plot(t, pv, color=WARM, lw=0.6)
ax[1].set(title="Molten volume (part-scale model)", xlabel="time, minutes", ylabel="mm³")
save(fig, "t3_history.png")

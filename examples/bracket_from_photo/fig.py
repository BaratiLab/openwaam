import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from model import bracket
from openwaam import Process
from openwaam.robot import BeadModel
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
bead = BeadModel.from_process(proc); lh, so = bead.layer_height_multibead, bead.step_over
s = bracket(); L = s.layers(lh, so)
# --- slicing figure
fig, axs = plt.subplots(2, 3, figsize=(16, 6.4))
for ax, k in zip(axs.ravel(), (2, 8, 16, 26, 38, 50)):
    for loop in L[k]:
        closed = np.allclose(loop[0], loop[-1])
        ax.plot(loop[:, 0] * 1e3, loop[:, 1] * 1e3, color="#2b6fe2" if closed else "#e2622b", lw=1.0)
    ax.set_aspect("equal"); ax.set_xlim(-200, 200); ax.set_ylim(-72, 72); ax.tick_params(labelsize=7)
    n_new = len(L[k]); ax.set_title(f"layer {k + 1} of {len(L)}, z = {(k + 1) * lh * 1e3:.0f} mm: {n_new} beads", fontsize=10, loc="left")
fig.suptitle("Bead centrelines in six layers (blue: closed rings, orange: single beads)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig("bracket_slices.png", dpi=120); plt.close(fig)
# --- analysis figure (needs the runs)
import os
if os.path.exists("tuned/fields.npz"):
    F = {t: np.load(f"{t}/fields.npz") for t in ("base", "tuned")}
    R = {t: json.load(open(f"{t}/report.json")) for t in ("base", "tuned")}
    f = F["base"]; x, y, z, born = f["x"] * 1e3, f["y"] * 1e3, f["z"] * 1e3, f["born"]
    jf = int(np.argmax(born.sum(axis=(0, 2))[: len(y) // 2]))            # plane of the front rail
    kz = [int(np.argmin(np.abs(z - v))) for v in (10, 60)]
    maps = [("peak temperature (°C)", f["peak_temperature"] - 273.15, "inferno", (1700, 3200)),
            ("time above the liquidus (s)", f["time_liquid"], "viridis", (0, 8)),
            ("cooling rate at solidification (K/s)", f["cooling_rate"], "cividis", (0, 800)),
            ("time above the beta transus since last melt (s)", f["time_above_critical"], "magma", (0, 30)),
            ("indicator: vaporisation", f["risk_vaporisation"], "magma", (0, 1)),
            ("indicator: lack of fusion", f["risk_lack_of_fusion"], "magma", (0, 1))]
    fig, axs = plt.subplots(len(maps), 3, figsize=(17, 2.15 * len(maps) + 0.6), gridspec_kw=dict(width_ratios=[1.5, 1.5, 1.5]), constrained_layout=True)
    for a, (nm, arr, cm, (lo, hi)) in enumerate(maps):
        arr = np.where(born, arr, np.nan)
        im = axs[a, 0].imshow(arr[:, jf, :].T, origin="lower", aspect="equal", cmap=cm, vmin=lo, vmax=hi, extent=[x[0], x[-1], 0, z[-1]])
        axs[a, 0].set_title(f"{nm}: vertical section along the front rail", fontsize=9, loc="left")
        for b, k in enumerate(kz):
            axs[a, 1 + b].imshow(arr[:, :, k].T, origin="lower", aspect="equal", cmap=cm, vmin=lo, vmax=hi, extent=[x[0], x[-1], y[0], y[-1]])
            axs[a, 1 + b].set_title(f"horizontal section at z = {z[k]:.0f} mm", fontsize=9, loc="left")
        for ax in axs[a]: ax.set_facecolor("#20262e"); ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=axs[a, :].tolist(), fraction=0.015, pad=0.01)
    fig.suptitle("Bracket in Ti-6Al-4V, starting settings: thermal-history maps and defect indicators on sections", x=0.01, ha="left", fontsize=12)
    fig.savefig("bracket_maps.png", dpi=115); plt.close(fig)
    IND = ["lack_of_fusion", "vaporisation", "melt_residence", "slow_cooling", "time_critical"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    w = 0.38
    ax[0].bar(np.arange(5) - w / 2, [100 * R["base"]["defect_fraction"][k] for k in IND], w, label="starting settings", color="#8a94a0")
    ax[0].bar(np.arange(5) + w / 2, [100 * R["tuned"]["defect_fraction"][k] for k in IND], w, label="arc power x0.8 (x0.7 on single beads)", color="#e2622b")
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels([k.replace("_", "\n") for k in IND], fontsize=8); ax[0].set_ylabel("% of the part flagged"); ax[0].legend(fontsize=8)
    ax[0].set_title("Defect indicators", loc="left", fontsize=10)
    for t, c in (("base", "#8a94a0"), ("tuned", "#e2622b")):
        ax[1].plot(F[t]["hist_t"] / 3600, F[t]["hist_Tmax"] - 273.15, lw=0.5, color=c, label=t)
    ax[1].set_ylim(0, 4500); ax[1].set_xlabel("build time (h)"); ax[1].set_ylabel("hottest point (°C)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Hottest point in the part through the build", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig("bracket_tuning.png", dpi=120); plt.close(fig)

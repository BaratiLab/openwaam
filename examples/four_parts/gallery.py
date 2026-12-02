import json, numpy as np, pickle
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from gtlib import render
from openwaam import Process
from openwaam.robot import BeadModel
from openwaam.solids import VoxelSolid
R = json.load(open("recon.json"))
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
bead = BeadModel.from_process(proc); lh, so = bead.layer_height_multibead, bead.step_over
ROWS = [("nozzle", "Bell nozzle, Inconel 718", 0.5, "v"), ("hook", "Crane hook, ER70S-6 steel", 0.5, "h"),
        ("rib", "Stiffened rib, Ti-6Al-4V", 0.6, "h"), ("elbow", "Flanged elbow", 0.5, None)]
IND = ["lack_of_fusion", "vaporisation", "melt_residence", "slow_cooling", "time_critical"]
fig, axs = plt.subplots(4, 5, figsize=(23, 16), gridspec_kw=dict(width_ratios=[1, 1, 1.1, 1.25, 1.0]))
for a, (name, title, frac, plane) in enumerate(ROWS):
    r = R[name]; s = VoxelSolid(np.load(f"rec_{name}.npy"), 1.5e-3)
    axs[a, 0].imshow(np.asarray(Image.open(f"in_{name}.png"))); axs[a, 0].set_title(f"{title}\ninput: {r['route']}", fontsize=10, loc="left")
    axs[a, 1].imshow(render(f"rec_{name}.stl", "iso", span=1.3 * max(s.size), target_z=s.height / 2))
    axs[a, 1].set_title(f"solid: {r['size_mm'][0]} x {r['size_mm'][1]} x {r['size_mm'][2]} mm\noverlap with the true part {r['iou']:.2f}, volume x{r['volume_ratio']:.2f}", fontsize=10, loc="left")
    L = s.layers(lh, so); k = int(frac * len(L))
    for loop in L[k]:
        closed = np.allclose(loop[0], loop[-1])
        axs[a, 2].plot(loop[:, 0] * 1e3, loop[:, 1] * 1e3, color="#2b6fe2" if closed else "#e2622b", lw=0.9)
    axs[a, 2].set_aspect("equal"); axs[a, 2].tick_params(labelsize=7)
    axs[a, 2].set_title(f"beads in layer {k + 1} of {len(L)}  ({r['bead_m']:.0f} m in all)\nblue: rings, orange: single beads", fontsize=10, loc="left")
    ax = axs[a, 3]
    if plane:
        f = np.load(f"{name}_build.npz"); B = json.load(open(f"{name}_build.json"))
        pk = np.where(f["born"], f["peak_temperature"] - 273.15, np.nan); x, y, z = f["x"] * 1e3, f["y"] * 1e3, f["z"] * 1e3
        lo, hi = np.nanpercentile(pk, 2), np.nanpercentile(pk, 98)
        if plane == "v":
            j = len(y) // 2; im = ax.imshow(pk[:, j, :].T, origin="lower", aspect="equal", cmap="inferno", vmin=lo, vmax=hi, extent=[x[0], x[-1], 0, z[-1]])
            ax.set_title("peak temperature (°C), section through the axis", fontsize=10, loc="left")
        else:
            kz = int(frac * len(z)); im = ax.imshow(pk[:, :, kz].T, origin="lower", aspect="equal", cmap="inferno", vmin=lo, vmax=hi, extent=[x[0], x[-1], y[0], y[-1]])
            ax.set_title(f"peak temperature (°C), section at z = {z[kz]:.0f} mm", fontsize=10, loc="left")
        ax.set_facecolor("#20262e"); ax.tick_params(labelsize=7); fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        ax5 = axs[a, 4]
        ax5.barh(np.arange(5)[::-1], [100 * B["fraction"][k_] for k_ in IND], color="#e2622b")
        ax5.set_yticks(np.arange(5)[::-1]); ax5.set_yticklabels([k_.replace("_", " ") for k_ in IND], fontsize=9); ax5.set_xlabel("% of the part flagged", fontsize=9)
        ax5.set_xlim(0, max(10, 110 * max(B["fraction"].values())))
        hms = lambda t: f"{int(t) // 3600} h {int(t) % 3600 // 60:02d} min"
        ax5.set_title(f"build {hms(B['build_time'])} ({hms(B['wait'])} waiting), {B['energy_in'] / 3.6e6:.1f} kWh\n"
                      f"{B['wire_volume'] * B['rho']:.1f} kg of wire, robot reaches every point", fontsize=10, loc="left")
    else:
        sup, _ = s.supported(); j = s.occ.shape[1] // 2
        img = np.where(s.occ[:, j, :], np.where(sup[:, j, :], 0.35, 1.0), np.nan)
        ax.imshow(img.T, origin="lower", aspect="equal", cmap="Oranges", vmin=0, vmax=1.1); ax.set_facecolor("#20262e"); ax.tick_params(labelsize=7)
        ax.set_title("printability, section: dark orange overhangs more than 30°", fontsize=10, loc="left")
        t = r["table"]
        axs[a, 4].axis("off")
        axs[a, 4].text(0, 0.95, "STOPPED at the printability check\n\n" + f"best of six build directions still leaves\n{100 * r['unsupported']:.0f} % of the volume overhanging\n\n"
                       + "overhang by build direction:\n" + "\n".join(f"   {u}: {100 * v:.0f} %" for u, v in t.items())
                       + "\n\nneeds a positioner (the bend built\nalong its own axis) or supports", va="top", fontsize=11)
    for ax_ in (axs[a, 0], axs[a, 1]): ax_.axis("off")
fig.tight_layout(); fig.savefig("four_parts.png", dpi=100)

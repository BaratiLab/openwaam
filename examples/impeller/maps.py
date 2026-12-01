import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from openwaam.defects import assess, criteria_for, history_maps, plot_maps, section_axial, INDICATORS
tags = dict(a.split("=") for a in sys.argv[1:])      # name=tag
F, R = {}, {}
for name, tag in tags.items():
    f = np.load(f"{tag}_fields.npz"); F[name] = {k: f[k] for k in f.files}
    R[name] = assess(F[name], criteria_for(name))
    short = tag
    plot_maps(F[name], history_maps(F[name]), f"{short}_history_maps.png", title=f"Thermal-history maps, {name}")
    plot_maps(F[name], R[name].risk, f"{short}_defect_maps.png", title=f"Defect indicators (0 = fine, 1 = at risk), {name}",
              cmaps={k: "magma" for k in INDICATORS}, limits={k: (0, 1) for k in INDICATORS})
if len(tags) == 2:
    names = list(tags)
    rows = [("peak temperature / liquidus", lambda f: f["peak_temperature"] / f["T_liquidus"], (1.0, 2.0), "inferno"),
            ("time liquid (s)", lambda f: f["time_liquid"], (0, 8), "viridis"),
            ("solidification cooling rate (K/s)", lambda f: f["cooling_rate"], (0, 700), "cividis"),
            ("time above the critical temperature (s)", lambda f: f["time_above_critical"], (0, 25), "magma")]
    fig, axs = plt.subplots(len(rows), 2, figsize=(13, 2.2 * len(rows) + 0.6), squeeze=False, constrained_layout=True)
    for i, (lab, fn, lim, cm) in enumerate(rows):
        for j, n in enumerate(names):
            f = F[n]; arr = np.where(f["born"], fn(f), np.nan)
            r, z, sec = section_axial(arr, f, 0.0)
            im = axs[i, j].imshow(sec.T, origin="lower", aspect="equal", cmap=cm, vmin=lim[0], vmax=lim[1],
                                  extent=[r[0]*1e3, r[-1]*1e3, 0, (z[-1] + 0.5*f["d"][2])*1e3])
            axs[i, j].set_facecolor("#20262e"); axs[i, j].tick_params(labelsize=7)
            extra = f", {f['T_critical']-273.15:.0f} °C, since last melt" if "critical" in lab else ""
            axs[i, j].set_title(f"{n}: {lab}{extra}", fontsize=9, loc="left")
        fig.colorbar(im, ax=axs[i, :].tolist(), fraction=0.02, pad=0.01)
    fig.suptitle("Same impeller, same arc settings, two alloys: sections through the axis", fontsize=12, x=0.01, ha="left")
    fig.savefig("compare_sections.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6))
    w = 0.38
    for j, n in enumerate(names):
        ax[0].bar(np.arange(len(INDICATORS)) + (j - 0.5) * w, [100 * R[n].fraction[k] for k in INDICATORS], w, label=n)
    ax[0].set_xticks(range(len(INDICATORS))); ax[0].set_xticklabels([k.replace("_", "\n") for k in INDICATORS], fontsize=8)
    ax[0].set_ylabel("% of the part at risk"); ax[0].legend(); ax[0].set_title("Defect indicators", loc="left", fontsize=10)
    for j, n in enumerate(names):
        f = F[n]; i = list(f["probe_names"]).index("hub core")
        ax[1].plot(f["hist_t"] / 3600, f["probes"][i] - 273.15, lw=0.8, label=n)
    ax[1].set_ylim(0, 1500); ax[1].set_xlabel("build time (h)"); ax[1].set_ylabel("°C"); ax[1].legend()
    ax[1].set_title("Temperature history of one point in the hub core", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig("compare_summary.png", dpi=130); plt.close(fig)

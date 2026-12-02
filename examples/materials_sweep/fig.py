import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
IND = ["lack_of_fusion", "vaporisation", "melt_residence", "slow_cooling", "time_critical"]
MATS = ["ER70S-6", "316L", "IN718", "Ti-6Al-4V", "Al-5356"]
R = {}
for f in glob.glob("*_p*.json"):
    d = json.load(open(f)); d["tag"] = f[:-5]
    split = d.get("wall_power", d["power"]) != d["power"]
    R[(d["material"], "split" if split else f"x{d['power']:g}")] = d
powers = ["x0.5", "x0.7", "x1", "x1.3", "split"]
fig, axs = plt.subplots(1, 6, figsize=(24, 4.6))
def heat(ax, get, title, vmax, fmt="{:.0f}"):
    A = np.full((len(MATS), len(powers)), np.nan)
    for i, m in enumerate(MATS):
        for j, p in enumerate(powers):
            if (m, p) in R: A[i, j] = get(R[(m, p)])
    im = ax.imshow(A, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(MATS)):
        for j in range(len(powers)):
            if np.isfinite(A[i, j]): ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center", fontsize=10, color="k" if A[i, j] < 0.6 * vmax else "w")
    ax.set_xticks(range(len(powers))); ax.set_xticklabels([p if p != "split" else "base up,\nwalls down" for p in powers], fontsize=8); ax.set_yticks(range(len(MATS))); ax.set_yticklabels(MATS if ax is axs[0] else [])
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("arc power")
heat(axs[0], lambda d: 100 * d["score"], "summed score (% flagged, all indicators)", 150)
for ax, k in zip(axs[1:], IND):
    heat(ax, lambda d, k=k: 100 * d["fraction"][k], k.replace("_", " ") + " (% of part)", 60)
fig.suptitle("Stiffened rib, same toolpath, five alloys. Arc power x1 = 1890 W at 6 mm/s (315 J/mm). Last column: base x1.3 and walls x0.7 (aluminium: base x1, walls x0.5)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig("materials_sweep.png", dpi=120); plt.close(fig)
# maps at x1.0 and at each alloy's best power
fig, axs = plt.subplots(len(MATS), 4, figsize=(20, 2.5 * len(MATS)), constrained_layout=True)
best = {}
for i, m in enumerate(MATS):
    have = [p for p in powers if (m, p) in R]
    if not have: continue
    best[m] = min(have, key=lambda p: R[(m, p)]["score"])
    for j, (p, lab) in enumerate((("x1", "starting power"), (best[m], "best of those tried"))):
        f = np.load(R[(m, p)]["tag"] + ".npz"); born = f["born"]; x, y, z = f["x"] * 1e3, f["y"] * 1e3, f["z"] * 1e3
        rel = np.where(born, f["peak_temperature"] / f["T_liquidus"], np.nan)
        flag = np.where(born, np.nanmax(np.stack([np.nan_to_num(f["risk_" + k]) for k in IND]), 0), np.nan)
        kz = int(np.argmin(np.abs(z - 20)))
        for c, (arr, cm, lim, nm) in enumerate(((rel, "inferno", (1.0, 2.0), "peak temperature / liquidus"), (flag, "magma", (0, 1), "highest indicator"))):
            ax = axs[i, 2 * j + c]
            im = ax.imshow(np.nanmax(arr[:, :, :], axis=2).T if False else arr[:, :, kz].T, origin="lower", aspect="equal", cmap=cm, vmin=lim[0], vmax=lim[1], extent=[x[0], x[-1], y[0], y[-1]])
            ax.set_facecolor("#20262e"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{m}, {p if p != 'split' else 'base up, walls down'} ({lab}): {nm}, z = {z[kz]:.0f} mm", fontsize=9, loc="left")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
fig.savefig("materials_maps.png", dpi=110); plt.close(fig)
print("%-10s %5s %6s %6s %6s %6s %6s %6s | %8s %7s %7s %7s | base LOF / wall vap" % ("alloy", "power", "score", "LOF", "vap", "melt", "slow", "crit", "pk/Tliq", "t_liq", "cool", "build h"))
for m in MATS:
    for p in powers:
        if (m, p) in R:
            d = R[(m, p)]; fr = d["fraction"]; md = d["median"]
            print("%-10s %5s %6.2f %6.1f %6.1f %6.1f %6.1f %6.1f | %8.2f %7.1f %7.0f %7.2f | %5.1f / %5.1f %s" % (m, p, d["score"], *(100 * fr[k] for k in IND), md["peak_over_liquidus"], md["time_liquid"], md["cooling_rate"], d["build_h"],
                  100 * d["base"]["lack_of_fusion"], 100 * d["walls"]["vaporisation"], "<- best" if best.get(m) == p else ""))

"""Figure: three published beads against the melt-pool solver, before and after the change of the freezing settings."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
meas = {1: (5.0, 1.6), 2: (7.0, 2.2), 3: (9.0, 3.0)}
cases = {"version 0.6": ("bead/long%d_0.4_neutral", "#5B6672"), "version 0.7": ("bead/var%s_freeze", "#F2681F")}
plt.rcParams.update({"font.size": 9}); fig, ax = plt.subplots(1, 4, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
tab = {}
for n in (1, 2, 3):
    a = ax[n - 1]; w, h = meas[n]; y = np.linspace(-w / 2, w / 2, 100)
    a.plot(y, h * (1 - (2 * y / w) ** 2), "k--", lw=1.2, label=f"measured {w:g} × {h:g} mm (drawn as a parabola)")
    for lab, (pat, c) in cases.items():
        f = (pat % n) if "long" in pat else (pat % ("" if n == 1 else n))
        d = np.load(f + "_fields.npz"); al = d["alpha"]; ks = int(d["ks"]); hh = float(d["h"]); r = np.load(f + "_sections.npy"); x = r[:, 0]; m = x >= x.max() - (0.010 if n == 1 else 0.008)
        i0, i1 = int(round(x[m].min() / hh)), int(round(x.max() / hh)) + 1
        prof = al[i0:i1, :, ks:].sum(axis=2).mean(axis=0) * hh * 1e3; yy = (np.arange(len(prof)) + 0.5) * hh * 1e3
        W, H = 1e3 * r[m, 2].mean(), 1e3 * r[m, 1].mean(); tab[f"{n}|{lab}"] = (W, H)
        a.plot(np.r_[-yy[::-1], yy], np.r_[prof[::-1], prof], color=c, lw=1.8, label=f"{lab}: {W:.1f} × {H:.2f} mm")
    a.set_xlim(-6, 6); a.set_ylim(0, 6.2); a.set_aspect("equal"); a.set_xlabel("y (mm)"); a.set_title(f"Bead {n}", loc="left"); a.legend(fontsize=7, loc="upper center")
    if n == 1: a.set_ylabel("height above the plate (mm)")
a = ax[3]; xs = np.arange(3)
for j, (lab, (pat, c)) in enumerate(cases.items()):
    a.bar(xs - 0.3 + j * 0.2, [100 * (tab[f"{n}|{lab}"][0] / meas[n][0] - 1) for n in (1, 2, 3)], 0.2, color=c, label=f"width, {lab}")
    a.bar(xs + 0.1 + j * 0.2, [100 * (tab[f"{n}|{lab}"][1] / meas[n][1] - 1) for n in (1, 2, 3)], 0.2, color=c, alpha=0.45, label=f"height, {lab}")
a.axhline(0, color="k", lw=0.8); a.set_xticks(xs); a.set_xticklabels(["bead 1", "bead 2", "bead 3"]); a.set_ylabel("error against measurement (%)"); a.legend(fontsize=7); a.set_title("Error", loc="left")
fig.tight_layout(); fig.savefig("bead_validation.png", dpi=150); json.dump(tab, open("bead_table.json", "w"), indent=1)

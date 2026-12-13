"""Plot the four campaign comparisons using archived metrics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import FIGURES
from paths import campaign_json as J
from paths import campaign_rows as rows

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
MK = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
    }
)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))

# (a) held-out walls, S mapping, J against dwell
m = [
    r
    for r in rows("pioneer_thermal", "results", "heldout_metrics.csv")
    if r["mapping"] == "S" and abs(float(r["voxel"]) - 0.002) < 1e-9
]
walls = [("M1_0", 0), ("M1_30", 30), ("M1_90", 90), ("M1_120", 120), ("M1_240", 240)]
names = {
    "A": "A nominal timing",
    "B": "B measured layer starts",
    "C": "C recorded motion",
    "D": "D recorded motion and power",
}
a = ax[0, 0]
for i, v in enumerate("ABCD"):
    y = [float(next(r["J"] for r in m if r["wall"] == w and r["variant"] == v)) for w, _ in walls]
    a.plot([d for _, d in walls], y, marker=MK[i], color=C[i], label=names[v])
fp = J("pioneer_thermal", "results", "frozen_params.json")["S"]
a.plot([60], [fp["J"]], marker="*", ms=9, color=INK, ls="none", label="calibration wall (C)")
a.set_xlabel("Dwell (s)")
a.set_ylabel("Error measure $J$ (in units of 2.2 K)")
a.set_ylim(0, None)
a.legend(fontsize=6.5, loc="upper right")
a.set_title("(a) Held-out PIONEER walls, surface probe", loc="left", fontsize=8, color=INK)

# (b) M2 layer height
e = rows("pioneer_thermal", "results_m2", "evaluation_m2.csv")
d = [float(r["dwell_s"]) for r in e]
b = ax[0, 1]
b.plot(
    d, [float(r["avg_layer_height_mm"]) for r in e], marker="o", ms=6, color=INK, ls="none", label="measured"
)
for i, (k, lab) in enumerate(
    (
        ("h_const_default_mm", "constant, model bead width"),
        ("h_const_cad_mm", "constant, CAD width"),
        ("h_Tlaw_strict_mm", "width law, strict"),
        ("h_Tlaw_1pt_mm", "width law, one-point anchor"),
    )
):
    b.plot(d, [float(r[k]) for r in e], marker=MK[i], color=C[i], label=lab, ms=4)
b.set_xlabel("Dwell (s)")
b.set_ylabel("Mean layer height (mm)")
b.legend(fontsize=6.5, loc="lower right")
b.set_title("(b) M2 walls (ER110SG), predicted before opening", loc="left", fontsize=8, color=INK)

# (c) recycled share against cell size
E = J("results_EFGH", "phase_E.json")["runs"]
c = ax[1, 0]
hs = [0.4, 0.3, 0.225]
for i, bd in enumerate((1, 2, 3)):
    c.plot(
        hs,
        [E[f"bead{bd}_h{h}_on"]["recycled_pct_of_fed_sym"] for h in hs],
        marker=MK[i],
        color=C[i],
        label=f"bead {bd}",
    )
c.invert_xaxis()
c.set_xticks(hs)
c.set_xlabel("Cell size (mm)")
c.set_ylabel("Recycled volume, % of fed")
c.set_ylim(0, None)
c.legend(fontsize=6.5, loc="upper left")
c.set_title("(c) Fragment recycling in the bead solver", loc="left", fontsize=8, color=INK)

# (d) impeller waits against fixture coefficient
H = J("results_EFGH", "phase_H.json")["combinations"]
dd = ax[1, 1]
for i, (al, lab) in enumerate((("IN718", "Inconel 718"), ("Ti-6Al-4V", "Ti-6Al-4V"), ("316L", "316L"))):
    hb = [30, 100, 200]
    mid = [
        next(x["total_wait_s"][al] for x in H if x["power_mult"] == 1.0 and x["h_base"] == h) / 60 for h in hb
    ]
    lo = [
        next(x["total_wait_s"][al] for x in H if x["power_mult"] == 0.85 and x["h_base"] == h) / 60
        for h in hb
    ]
    hi = [
        next(x["total_wait_s"][al] for x in H if x["power_mult"] == 1.15 and x["h_base"] == h) / 60
        for h in hb
    ]
    off = (i - 1) * 4
    dd.errorbar(
        [h + off for h in hb],
        mid,
        yerr=[[m_ - l for m_, l in zip(mid, lo)], [h_ - m_ for m_, h_ in zip(mid, hi)]],
        marker=MK[i],
        color=C[i],
        label=lab,
        capsize=2,
        elinewidth=1,
    )
dd.set_xlabel(r"Fixture coefficient $h_\mathrm{base}$ (W m$^{-2}$ K$^{-1}$)")
dd.set_ylabel("Total interpass wait (min)")
dd.set_ylim(0, None)
dd.legend(fontsize=6.5, loc="upper right")
dd.set_title("(d) Impeller: wait against fixture heat loss", loc="left", fontsize=8, color=INK)
fig.tight_layout()
fig.savefig(FIGURES / "prospective.pdf", metadata={"CreationDate": None})
fig.savefig(FIGURES / "prospective.png", dpi=200)

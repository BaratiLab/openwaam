"""Figure for the three further PIONEER checks: layer height, plate bow and defect map against dwell."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
C_MEAS, C_MODEL, C_ALT, GREY = "#222222", "#257de0", "#f47230", "#8a8f98"
DW = [0, 30, 60, 90, 120, 240]
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def xaxis(a):
    a.set_xticks(range(6)); a.set_xticklabels([str(d) for d in DW]); a.set_xlabel("dwell between layers (s)")


fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
x = np.arange(6)

# (a) layer height
lh = json.load(open(os.path.join(R, "layer_height.json")))
df = pd.DataFrame(lh["rows"])
a = ax[0]
a.plot(x, df.layer_height_measured_mm, "o-", color=C_MEAS, lw=1.5, ms=5, label="measured (wall height / 32)")
a.axhline(lh["model"]["layer_height_own_width_mm"], color=C_MODEL, lw=2, label=f"bead model, own width {lh['model']['bead_width_mm']:.1f} mm")
a.axhline(lh["model"]["layer_height_cad_width_mm"], color=C_MODEL, lw=1.5, ls="--", label="bead model, CAD width 5 mm")
a.set_ylabel("average layer height (mm)"); xaxis(a); a.set_ylim(1.1, 1.75)
a.legend(loc="lower right", fontsize=7, frameon=False)
a.set_title("(a) layer height", loc="left", fontsize=9)

# (b) bow
mb = json.load(open(os.path.join(R, "metrology_bow.json")))
a = ax[1]
free = [mb[f"M1_{d}_Free"]["edge_sagitta_mm"] for d in DW]
clamp = [mb[f"M1_{d}_Clamping"]["edge_sagitta_mm"] for d in DW]
a.plot(x, free, "o-", color=C_MEAS, lw=1.5, ms=5, label="measured, free (scan)")
a.plot(x, clamp, "o", color=C_MEAS, mfc="white", ms=5, label="measured, in fixture (scan)")
pred = {}
for f in glob.glob(os.path.join(R, "distortion_*.json")):
    for k, v in json.load(open(f)).items():
        pred[k] = v
for case, st, lab in (("corners", "s-", "OpenWAAM, corner clamps"), ("bottom", "^--", "OpenWAAM, underside held")):
    y = [pred.get(f"M1_{d}_{case}", {}).get("edge_sagitta_mm", np.nan) for d in DW]
    if np.isfinite(y).any():
        a.plot(x, y, st, color=C_MODEL, lw=1.5 if case == "corners" else 1.0, ms=5, label=lab)
pf = json.load(open(os.path.join(R, "providers_fe_bow.json")))
yp = [pf.get(f"M1_{d}", {}).get("final", {}).get("edge_sagitta_mm", np.nan) for d in DW]
a.plot(x, yp, "D", color=C_ALT, ms=4.5, label="providers' FE (plate not released)")
a.axhline(0, color=GREY, lw=0.8)
a.set_ylabel("plate-edge sagitta over 250 mm (mm)"); xaxis(a); a.set_ylim(-0.1, 2.0)
a.legend(loc="center left", bbox_to_anchor=(0.3, 0.3), fontsize=7, frameon=False)
a.set_title("(b) plate bow", loc="left", fontsize=9)

# (c) defect map against RT
dm = json.load(open(os.path.join(R, "defect_map_vs_rt.json")))
a = ax[2]
por = [100 * dm[f"M1_{d}"]["porosity_fraction"] for d in DW]
lof = [100 * dm[f"M1_{d}"]["lack_of_fusion_fraction"] for d in DW]
a.bar(x - 0.19, por, 0.36, color=C_MODEL, label="flagged porosity")
a.bar(x + 0.19, lof, 0.36, color=C_MODEL, alpha=0.35, label="flagged lack of fusion")
for i, d in enumerate(DW):
    r = dm[f"M1_{d}"]
    txt = ("RT\nrejected" if r["rt_result"] == "rejected" else "RT\naccepted") + f"\n({r['rt_indications']})"
    a.text(i, 37, txt, ha="center", va="bottom", fontsize=6.5, color=C_ALT if r["rt_result"] == "rejected" else C_MEAS,
           fontweight="bold" if r["rt_result"] == "rejected" else "normal")
a.set_ylim(0, 46); a.set_ylabel("share of the wall flagged (%)"); xaxis(a)
a.legend(loc="upper left", fontsize=7, frameon=False, bbox_to_anchor=(0, 0.8))
a.set_title("(c) defect map (2 mm, defaults) vs X-ray", loc="left", fontsize=9)

for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(R, f"figure_pioneer_extra.{ext}"), dpi=200)
print("saved")

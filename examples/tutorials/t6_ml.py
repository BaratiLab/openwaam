"""Tutorial 6. Bead size from published data, calibrated to your own cell (needs: pip install "openwaam[ml]").

    python examples/tutorials/t6_ml.py        (about 5 seconds)
"""
import numpy as np
import matplotlib.pyplot as plt

from common import ACCENT, COOL, INK, WARM, save
from openwaam.ml import BeadModel, load_beads, load_sources

beads = load_beads()
print(len(beads), "beads from", beads.source.nunique(), "sources;", beads.family.value_counts().to_dict())
print(load_sources().head(4).to_string(index=False))

# 1. train on everything and ask for one bead
model = BeadModel().fit(beads)
print(model.predict("ER70S-6", wire_mm=1.2, wfs_m_min=4.0, ts_mm_s=6.0, V=17.8, I=164))

# 2. pretend one paper is "your cell": the model has never seen it
mine = beads[beads.source == "Subadra 2024"].sample(frac=1.0, random_state=1)
model = BeadModel().fit(beads[beads.source != "Subadra 2024"])
five, rest = mine.iloc[:5], mine.iloc[5:]
before = model.predict_frame(rest)
factors = model.calibrate(five)                   # five of your own beads
after = model.predict_frame(rest)
err = lambda p, q: float(np.median(np.abs(p[q].values - rest[q].values) / rest[q].values)) * 100
print("factors", {k: round(v, 2) for k, v in factors.items()})
print("width error %.0f %% -> %.0f %%, height error %.0f %% -> %.0f %%" % (err(before, "width_mm"), err(after, "width_mm"), err(before, "height_mm"), err(after, "height_mm")))

# pictures
fam_col = {"stainless": COOL, "steel": INK, "titanium": ACCENT, "aluminium": WARM, "magnesium": "#15803d"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for fam, g in beads.groupby("family"):
    ax[0].scatter(g.deposit_mm2, g.width_mm, s=10, color=fam_col[fam], label=f"{fam} ({len(g)})", alpha=0.7)
    ax[1].scatter(g.deposit_mm2, g.height_mm, s=10, color=fam_col[fam], alpha=0.7)
ax[0].set(title="Bead width in the published data", xlabel="wire volume per bead length, mm²", ylabel="width, mm"); ax[0].legend(frameon=False, fontsize=9)
ax[1].set(title="Bead height", xlabel="wire volume per bead length, mm²", ylabel="height, mm")
save(fig, "t6_data.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
for a, q, name in ((ax[0], "width_mm", "Width"), (ax[1], "height_mm", "Height")):
    lo, hi = 0.9 * min(rest[q].min(), before[q].min(), after[q].min()), 1.1 * max(rest[q].max(), before[q].max(), after[q].max())
    a.plot([lo, hi], [lo, hi], color=INK, lw=1)
    a.scatter(rest[q], before[q], s=22, color=WARM, label="before calibration (%.0f %%)" % err(before, q))
    a.scatter(rest[q], after[q], s=22, color=COOL, label="after 5 beads (%.0f %%)" % err(after, q))
    a.set(title=f"{name}: a cell the model had not seen", xlabel="measured, mm", ylabel="predicted, mm", xlim=(lo, hi), ylim=(lo, hi)); a.set_aspect("equal"); a.legend(frameon=False, fontsize=9)
save(fig, "t6_calibration.png")

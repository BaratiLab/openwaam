"""Tutorial 4. Where defects may form, and how much the part distorts.

    python examples/tutorials/t4_defects.py        (about 3 minutes)
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import FIG, OUT, MATERIAL, save, simulated_build
from openwaam.defects import criteria_for, defect_map
from openwaam.partscale import estimate_distortion
from openwaam.viz import plot_distortion

plan, model = simulated_build()

# 1. the defect map: every voxel marked sound, possible lack of fusion, possible porosity, or both
dm = defect_map(model.fields(), criteria_for(MATERIAL))
s = dm.summary()
for kind in ("lack_of_fusion", "porosity"):
    print(kind, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s[kind].items()})
for r in dm.regions[:5]:
    print("region %d: %s, %.0f mm3, layers %s, cause: %s" % (r["id"], r["type"], r["volume_mm3"], r["layers"], r["cause"]))
dm.plot(os.path.join(FIG, "t4_defect_map.png"), title="Possible lack of fusion and porosity, flanged hub in ER70S-6")
dm.regions_csv(os.path.join(OUT, "hub_defect_regions.csv"))
print("wrote docs/images/tutorials/t4_defect_map.png")

# 2. the two risks behind the map, as numbers from 0 to 1
f = dm.fields; x, z = f["x"] * 1e3, f["z"] * 1e3; j = len(f["y"]) // 2; ext = [x[0], x[-1], z[0], z[-1]]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
for a, (name, arr) in zip(ax, (("Risk of lack of fusion", dm.lof), ("Risk of porosity", dm.porosity))):
    im = a.imshow(arr[:, j, :].T, origin="lower", extent=ext, cmap="YlOrRd", vmin=0, vmax=1, aspect="equal")
    a.set(title=name, xlabel="mm", ylabel="height, mm"); fig.colorbar(im, ax=a, shrink=0.8)
save(fig, "t4_risks.png")

# 3. distortion after the clamps are released. "block" is the setting calibrated on a solid multi-bead section.
d = estimate_distortion(model, setting="block", clamp="bottom", release=True)
print("largest displacement %.2f mm, plate bow %.2f mm" % (d["max_displacement"] * 1e3, d["substrate_bow"] * 1e3))
print("confidence:", d["confidence"])
plot_distortion(d["result"], os.path.join(FIG, "t4_distortion.png"))
print("wrote docs/images/tutorials/t4_distortion.png")

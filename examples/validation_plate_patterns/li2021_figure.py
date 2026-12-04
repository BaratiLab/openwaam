"""Bar chart of the pattern experiment: measured against the two strain conventions."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
res = json.load(open(sys.argv[1]))
get = lambda v, c, k: next(r[k] for r in res if r["variant"] == v and r["case"] == c)
names = ["raster,\nin sequence", "raster,\nfrom both sides", "rings,\ninside out", "rings,\noutside in"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); x = np.arange(4); w = 0.2
for a, key, mk, title, unit in ((ax[0], "free_end_in_fixture_mm", "free_end_mm", "(a) rise of the free end, part in its fixture", "mm"),
                                (ax[1], "S_mm", "S_mm", "(b) released: summed distance of 36 points from their plane", "mm")):
    a.bar(x - 1.5 * w, [next(r["measured"][mk] for r in res if r["case"] == c) for c in (1, 2, 3, 4)], w, color="#14181F", label="measured (Li et al. 2021)")
    a.bar(x - 0.5 * w, [get("along", c, key) for c in (1, 2, 3, 4)], w, color="#8A6A5A", label="model: shrinkage along the bead (wall setting)")
    a.bar(x + 0.5 * w, [get("isotropic", c, key) for c in (1, 2, 3, 4)], w, color="#5B6672", label="model: shrinkage in every direction")
    a.bar(x + 1.5 * w, [get("tuned", c, key) for c in (1, 2, 3, 4)], w, color="#F2681F", label="model: tuned on (a), 0.35 along and 1.5 across")
    a.axhline(0, color="k", lw=0.6); a.set_xticks(x); a.set_xticklabels(names, fontsize=8); a.set_ylabel(unit); a.set_title(title, fontsize=10)
    a.grid(axis="y", alpha=0.25); a.legend(fontsize=6.8)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=170)

import json, numpy as np, sys
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from gt import render
from openwaam import Process
from openwaam.robot import BeadModel
from openwaam.solids import VoxelSolid
R = json.load(open("results.json"))
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
bead = BeadModel.from_process(proc); lh, so = bead.layer_height_multibead, bead.step_over
V = lambda k, v: f"img_{k}_{v}.png"
rows = [(1, [V("nozzle", "front")], 0.5), (2, [V("plate", "top")], 0.5), (3, [V("gusset", v) for v in ("front", "side", "top")], 0.3),
        (5, [V("tee", v) for v in ("front", "side", "top")], 0.5), (7, ["/mnt/user-data/uploads/635d2c8e-image.png"], 0.4),
        (8, ["/mnt/user-data/uploads/047d830c-image.webp"], 0.5)]
fig, axs = plt.subplots(len(rows), 4, figsize=(17, 3.5 * len(rows)), gridspec_kw=dict(width_ratios=[1.25, 1, 1.15, 1.0]))
for a, (i, imgs, frac) in enumerate(rows):
    r = R[i]; occ = np.load(f"rec_{i}.npy"); s = VoxelSolid(occ, 1.5e-3)
    ims = [np.asarray(Image.open(p).convert("RGB")) for p in imgs]
    if i == 7: ims = [ims[0][20:300, 0:335]]
    hmax = max(im.shape[0] for im in ims)
    strip = np.concatenate([np.pad(im, ((0, hmax - im.shape[0]), (0, 0), (0, 0)), constant_values=255) for im in ims], 1)
    axs[a, 0].imshow(strip); axs[a, 0].set_title(("input: " + r["case"]), fontsize=10, loc="left")
    span = 1.25 * max(s.size); im = render(f"rec_{i}.stl", "iso", span=span, target_z=s.height / 2)
    axs[a, 1].imshow(im); axs[a, 1].set_title(f"solid ({r['size_mm'][0]} x {r['size_mm'][1]} x {r['size_mm'][2]} mm, {r['up']} up)", fontsize=10, loc="left")
    L = s.layers(lh, so); k = int(frac * len(L))
    for loop in L[k]:
        closed = np.allclose(loop[0], loop[-1])
        axs[a, 2].plot(loop[:, 0] * 1e3, loop[:, 1] * 1e3, color="#2b6fe2" if closed else "#e2622b", lw=0.9)
    axs[a, 2].set_aspect("equal"); axs[a, 2].set_title(f"beads in layer {k + 1} of {len(L)} (orange: single-bead walls)", fontsize=10, loc="left")
    axs[a, 2].tick_params(labelsize=7)
    t = []
    if "iou" in r: t += [f"overlap with the true part (IoU): {r['iou']:.2f}", f"volume vs true: x{r['volume_ratio']:.2f}"]
    else: t += ["no ground truth for this photo"]
    t += [f"how it was made: {r['source'].split(':')[0].split(';')[0]}", "",
          f"layers: {r['layers']},  bead: {r['bead_m']:.0f} m", f"slice area reached by a bead: {100 * r['covered']:.1f} %",
          f"wire / solid volume: {r['wire_over_solid']:.2f}", f"overhanging > 30 deg: {100 * r['unsupported']:.0f} %", ""]
    t += ["3-axis printable as is" if r["unsupported"] < 0.02 else "NOT printable without support", ""]
    axs[a, 3].text(0.0, 0.98, "\n".join(t), va="top", fontsize=10.5, family="DejaVu Sans")
    for ax in (axs[a, 0], axs[a, 1], axs[a, 3]): ax.axis("off")
fig.tight_layout(); fig.savefig("generic_results.png", dpi=110)

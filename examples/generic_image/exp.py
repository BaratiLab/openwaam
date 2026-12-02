"""Image -> solid -> WAAM plan for parts with known geometry, the impeller photo and the bracket photo."""
import sys, json, time, numpy as np
sys.path.insert(0, ".")
from gt import PARTS
from openwaam import Process
from openwaam.vision import part_from_images, silhouette, guess_kind
from openwaam.workflow import plan_build
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
V = lambda k, v: f"img_{k}_{v}.png"
CASES = [
    ("nozzle, side view, auto", "nozzle", lambda: part_from_images(V("nozzle", "front"), 0.120, kind="auto")),
    ("nozzle, side view, bore given", "nozzle", lambda: part_from_images(V("nozzle", "front"), 0.120, kind="revolve", bore=0.018)),
    ("plate, top view, auto", "plate", lambda: part_from_images(V("plate", "top"), 0.140, kind="auto", height=0.024)),
    ("gusset, 3 views", "gusset", lambda: part_from_images({v: V("gusset", v) for v in ("front", "side", "top")}, 0.120)),
    ("gusset, front + side", "gusset", lambda: part_from_images({v: V("gusset", v) for v in ("front", "side")}, 0.120)),
    ("tee, 3 views", "tee", lambda: part_from_images({v: V("tee", v) for v in ("front", "side", "top")}, 0.135)),
    ("tee, one oblique photo, auto", "tee", lambda: part_from_images(V("tee", "iso"), 0.135, kind="auto", height=0.07)),
    ("impeller photo, auto", None, lambda: part_from_images("/mnt/user-data/uploads/635d2c8e-image.png", 0.200, kind="auto", height=0.07, index=0)),
    ("bracket photo, extruded", None, lambda: part_from_images("/mnt/user-data/uploads/047d830c-image.webp", 0.400, kind="extrude", height=0.016)),
]
out = []
for name, gt, make in CASES:
    t0 = time.time()
    s = make()
    row = dict(case=name, source=s.source, size_mm=[round(1e3 * v) for v in s.size])
    if gt:
        g = PARTS[gt]()
        row.update(iou=s.iou(g), volume_ratio=s.occ.sum() / g.occ.sum())
    b, up, tab = s.best_orientation()
    plan = plan_build(b, proc, arm=None)
    a = b.analysis(plan.bead.width)
    cov = b.coverage(plan.layer_height, plan.step_over)
    row.update(up=up, unsupported=a["unsupported_fraction"], floating=a["floating_fraction"], thin=a["thin_fraction"],
               layers=plan.toolpath.n_layers, bead_m=plan.toolpath.weld_length, covered=cov["covered"], outside=cov["outside"],
               wire_over_solid=plan.toolpath.deposited_volume(proc.bead_area) / b.volume()["total"],
               warnings=b.printability(plan.bead.width), seconds=time.time() - t0)
    b.save_stl("rec_%d.stl" % len(out))
    np.save("rec_%d.npy" % len(out), b.occ)
    out.append(row)
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("case", "source", "warnings")}, flush=True)
json.dump(out, open("results.json", "w"), indent=1, default=float)

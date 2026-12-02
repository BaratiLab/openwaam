"""Image or mesh -> solid for the four parts; overlap with the truth, printability, plan."""
import sys, json, pickle, numpy as np, trimesh
from PIL import Image
from parts4 import PARTS
from gtlib import render
from openwaam import Process
from openwaam.vision import part_from_images
from openwaam.reconstruct import mesh_to_solid
from openwaam.solids import VoxelSolid
from openwaam.workflow import plan_build
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
def best_iou(a, g):
    best = 0
    for up in ("+z", "-z", "+x", "-x", "+y", "-y"):
        o = a.oriented(up)
        for k in range(4):
            best = max(best, VoxelSolid(np.rot90(o.occ, k, axes=(0, 1)), o.h).trimmed().iou(g))
    return best
out = {}
for name, f in PARTS.items():
    g = f(); g.save_stl(f"gt_{name}.stl")
    span = 1.2 * max(g.size)
    if name == "nozzle":
        Image.fromarray(render(f"gt_{name}.stl", "front", span=span, target_z=g.height / 2)).save(f"in_{name}.png")
        s = part_from_images(f"in_{name}.png", max(g.size[0], g.height) - 2 * g.h, kind="revolve", wall=0.006); route = "side-view image, revolved; wall thickness given"
    elif name == "hook":
        Image.fromarray(render(f"gt_{name}.stl", "top", span=span, target_z=g.height / 2)).save(f"in_{name}.png")
        s = part_from_images(f"in_{name}.png", max(g.size[:2]) - 2 * g.h, kind="auto", height=0.040); route = "top-view image, extruded; thickness given"
    else:
        Image.fromarray(render(f"gt_{name}.stl", "iso", span=span, target_z=g.height / 2)).save(f"in_{name}.png")
        tr = g.mesh(); v = tr.reshape(-1, 3); v = (v - v.mean(0)) / np.ptp(v, axis=0).max(); v = v[:, [0, 2, 1]] * [1, 1, -1]
        trimesh.Trimesh(vertices=v, faces=np.arange(len(v)).reshape(-1, 3), process=True).export(f"in_{name}.glb")
        s = mesh_to_solid(f"in_{name}.glb", max(g.size) - 2 * g.h, up="+z"); route = "mesh file (unit scale, y up), filled by ray vote"
    iou = best_iou(s, g)
    b, up, tab = s.best_orientation()
    plan = plan_build(b, proc, arm=None)
    a = b.analysis(plan.bead.width); cov = b.coverage(plan.layer_height, plan.step_over)
    out[name] = dict(route=route, iou=iou, volume_ratio=float(s.occ.sum() / g.occ.sum()), up=up, table={u: v[0] for u, v in tab.items()},
                     size_mm=[round(1e3 * v) for v in b.size], unsupported=a["unsupported_fraction"], thin=a["thin_fraction"],
                     layers=plan.toolpath.n_layers, bead_m=plan.toolpath.weld_length, covered=cov["covered"],
                     wire_over_solid=plan.toolpath.deposited_volume(proc.bead_area) / b.volume()["total"], volume_cm3=1e6 * b.volume()["total"],
                     warnings=b.printability(plan.bead.width))
    np.save(f"rec_{name}.npy", b.occ); b.save_stl(f"rec_{name}.stl")
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items() if k not in ("table", "warnings")}, flush=True)
    print("   ", {u: round(v, 2) for u, v in out[name]["table"].items()}, out[name]["warnings"], flush=True)
json.dump(out, open("recon.json", "w"), indent=1, default=float)

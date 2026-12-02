"""How well does a generated-style mesh (unit scale, arbitrary up, holes, noise) come back as a solid?"""
import sys, numpy as np, itertools
sys.path.insert(0, ".")
from gt import PARTS
from openwaam.reconstruct import mesh_to_solid
from openwaam.solids import VoxelSolid
import trimesh
def best_iou(a, g):
    best = 0
    for up in ("+z", "-z", "+x", "-x", "+y", "-y"):
        o = a.oriented(up)
        for k in range(4):
            best = max(best, VoxelSolid(np.rot90(o.occ, k, axes=(0, 1)), o.h).trimmed().iou(g))
    return best
rng = np.random.default_rng(1)
for name, f in PARTS.items():
    g = f(); tris = g.mesh()
    size = max(g.size) - 2 * g.h * (1 if np.argmax(g.size) < 2 else 0)
    v = tris.reshape(-1, 3); v = (v - v.mean(0)) / np.ptp(v, axis=0).max()            # unit box, like a generated asset
    v = v[:, [0, 2, 1]] * [1, 1, -1]                                                  # y-up, as GLB files are
    T = v.reshape(-1, 3, 3)
    for label, drop, noise in (("clean", 0.0, 0.0), ("2 % of faces missing", 0.02, 0.0), ("holes + 0.3 % surface noise", 0.02, 0.003)):
        m = trimesh.Trimesh(vertices=T.reshape(-1, 3), faces=np.arange(len(T) * 3).reshape(-1, 3), process=True)   # shared vertices
        m.vertices = m.vertices + rng.normal(0, noise, m.vertices.shape) if noise else m.vertices
        m.update_faces(rng.random(len(m.faces)) >= drop)
        m.export(f"gen_{name}.glb")
        s = mesh_to_solid(f"gen_{name}.glb", size, h=g.h)
        print(f"{name:8s} {label:24s} IoU {best_iou(s, g):.3f}  volume x{s.occ.sum() / g.occ.sum():.2f}  {s.source.split(';')[-1].strip()}", flush=True)

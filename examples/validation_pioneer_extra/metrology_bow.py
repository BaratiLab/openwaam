"""Plate bow of the PIONEER M1 walls from the metrology scans (Clamping and Free STL).

The scans are in the scanner's frame. The wall (the points well above the plate) gives the
long axis u and the centre; v is across the plate; z is up. Bow is measured as a sagitta, which
does not depend on how the plate rests or on a rigid tilt: along a strip of the plate top
(near each long edge, and beside the wall) the height z(u) is fitted with a parabola, and

    sagitta = z(ends, u = +-L/2) - z(centre)  (mm, positive when the ends are higher, i.e. the
              plate is bent concave up by the shrinking wall)

with L = 250 mm, the plate length. Run with python -I; paths come in as arguments.
"""
import argparse, glob, json, os
import numpy as np
import trimesh

L_PLATE, W_PLATE = 250.0, 150.0


def frame(c, n, area):
    up = n[:, 2] > 0.9
    zs = c[up, 2]
    # plate-top level: the up-facing height band with the largest area (the plate top is the
    # largest flat surface in every scan; the table around it is partly hidden)
    h, e = np.histogram(zs, bins=np.arange(zs.min(), zs.max() + 3, 3.0), weights=area[up])
    i = int(np.argmax(h)); sel = (zs >= e[i] - 2) & (zs < e[i + 1] + 2)
    z_top = float(np.median(zs[sel]))
    w = c[c[:, 2] > z_top + 20]
    m = w[:, :2].mean(0)
    _, U = np.linalg.eigh(np.cov((w[:, :2] - m).T))
    a = U[:, 1]                                                 # long axis of the wall
    u0 = (w[:, :2] - m) @ a
    m = m + a * 0.5 * (np.percentile(u0, 0.5) + np.percentile(u0, 99.5))   # wall mid-length
    return m, a, z_top


def profiles(path, edge_band=(3.0, 10.0), near_wall=(12.0, 22.0), bin_mm=5.0):
    mesh = trimesh.load(path, process=False)
    c, n, A = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    m, a, z_top = frame(c, n, A)
    b = np.array([-a[1], a[0]])
    u = (c[:, :2] - m) @ a; v = (c[:, :2] - m) @ b; z = c[:, 2]
    up = (n[:, 2] > 0.9) & (np.abs(z - z_top) < 4.0)
    # plate outline from up-facing plate-top points: outermost 1 mm bins that are well filled
    # (stray scan patches on clamps or the table are small and are dropped)
    def extent(q, other, lim):
        s = up & (np.abs(other) < lim)
        h, e = np.histogram(q[s], bins=np.arange(-200, 201, 1.0))
        full = np.nonzero(h > 0.5 * np.percentile(h, 90))[0]
        return [float(e[full[0]]), float(e[full[-1] + 1])]
    out = dict(file=os.path.basename(path), faces=int(len(mesh.faces)),
               edge_length_median_mm=float(np.median(mesh.edges_unique_length)),
               z_plate_top_mm=float(z_top),
               plate_u_extent_mm=extent(u, v, 70.0), plate_v_extent_mm=extent(v, u, 80.0))
    uc = 0.5 * sum(out["plate_u_extent_mm"]); vc = 0.5 * sum(out["plate_v_extent_mm"])
    out["wall_offset_from_plate_centre_mm"] = [float(-uc), float(-vc)]
    half_v = 0.5 * (out["plate_v_extent_mm"][1] - out["plate_v_extent_mm"][0])
    strips = {"edge_-": lambda vv: (half_v - (vc - vv) >= edge_band[0]) & (half_v - (vc - vv) <= edge_band[1]) & (vv < vc),
              "edge_+": lambda vv: (half_v - (vv - vc) >= edge_band[0]) & (half_v - (vv - vc) <= edge_band[1]) & (vv > vc),
              "wall_-": lambda vv: (-vv >= near_wall[0]) & (-vv <= near_wall[1]),
              "wall_+": lambda vv: (vv >= near_wall[0]) & (vv <= near_wall[1])}
    out["strips"] = {}
    for name, f in strips.items():
        s = up & f(v) & (np.abs(u - uc) < L_PLATE / 2 - 3)
        uu, zz, ww = u[s] - uc, z[s], A[s]
        # robust parabola (two passes, 3-sigma clip): removes clamp toes and spatter
        keep = np.ones(len(uu), bool)
        for _ in range(3):
            p = np.polyfit(uu[keep], zz[keep], 2, w=np.sqrt(ww[keep]))
            r = zz - np.polyval(p, uu); sd = np.std(r[keep]); keep = np.abs(r) < 3 * sd + 1e-6
        sag = p[0] * (L_PLATE / 2) ** 2
        bins = np.arange(-L_PLATE / 2, L_PLATE / 2 + bin_mm, bin_mm)
        idx = np.digitize(uu[keep], bins) - 1
        prof = [float(np.median(zz[keep][idx == i])) if (idx == i).sum() > 5 else None for i in range(len(bins) - 1)]
        out["strips"][name] = dict(sagitta_mm=float(sag), tilt_mm_per_m=float(p[1] * 1e3), rms_residual_mm=float(sd),
                                   points=int(keep.sum()), u_covered_mm=[float(uu[keep].min()), float(uu[keep].max())],
                                   profile_u_mm=[float(x) for x in 0.5 * (bins[1:] + bins[:-1])], profile_z_mm=prof)
    e = [out["strips"][k]["sagitta_mm"] for k in ("edge_-", "edge_+")]
    w = [out["strips"][k]["sagitta_mm"] for k in ("wall_-", "wall_+")]
    out["edge_sagitta_mm"] = float(np.mean(e)); out["edge_sagitta_diff_mm"] = float(abs(e[0] - e[1]))
    out["near_wall_sagitta_mm"] = float(np.mean(w))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("PIONEER_ROOT", "."), "5. METROLOGY", "M1"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "metrology_bow.json"))
    a = ap.parse_args()
    res = {}
    for d in (0, 30, 60, 90, 120, 240):
        for state in ("Clamping", "Free"):
            p = os.path.join(a.root, f"M1_{d}", f"M1_{d}_{state}.stl")
            r = profiles(p); res[f"M1_{d}_{state}"] = r
            print(f"M1_{d:<3d} {state:8s} edge sagitta {r['edge_sagitta_mm']:+.2f} mm (sides differ {r['edge_sagitta_diff_mm']:.2f}), "
                  f"beside wall {r['near_wall_sagitta_mm']:+.2f} mm, plate {np.ptp(r['plate_u_extent_mm']):.0f} x {np.ptp(r['plate_v_extent_mm']):.0f} mm, "
                  f"rms {r['strips']['edge_-']['rms_residual_mm']:.2f}", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)

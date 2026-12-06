"""Layer height of the PIONEER M1 walls against dwell: OpenWAAM bead model against measurement.

Model: BeadModel.from_process with the AML process (131 A, 13.4 V, 4 m/min, 1.2 mm wire,
10 mm/s), default aspect ratio 3.5 and deposition efficiency 0.98; layer_height_wall for the
CAD wall width (5 mm) and for the wall width measured on the Free scan.
Measured: average layer height = measured wall height / 32 (WALLSpecimensMeasurements.xlsx);
wall width from the Free STL (median over the central 150 mm of the largest width between
10 mm above the plate and 5 mm below the wall top).
Covariate (not fitted): mean landing temperature of the wall metal (temperature of the metal
below at the instant of deposition) from the 2 mm thermal fields, central 100 mm, layers 2-32.

"""
import argparse, json, os
import numpy as np
import pandas as pd
import trimesh
from openwaam import Process
from openwaam.robot import BeadModel
import metrology_bow as mb

HERE = os.path.dirname(os.path.abspath(__file__))
DWELLS = (0, 30, 60, 90, 120, 240)


def wall_width(stl):
    mesh = trimesh.load(stl, process=False)
    c, n, A = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    m, a, z_top = mb.frame(c, n, A)
    b = np.array([-a[1], a[0]])
    u = (c[:, :2] - m) @ a; v = (c[:, :2] - m) @ b; z = c[:, 2]
    z_wall = np.percentile(z[np.abs(v) < 5], 99.5)
    s = (z > z_top + 10) & (z < z_wall - 5) & (np.abs(u) < 75) & (np.abs(v) < 10)
    bins = np.arange(-75, 76, 2.0)
    i = np.digitize(u[s], bins)
    w = [np.ptp(v[s][i == k]) for k in range(1, len(bins)) if (i == k).sum() > 50]
    # cross-section above the plate top: width at each height (0.5 mm bands) summed over height,
    # in 2 mm slices along the wall, median over the slices
    s2 = (z > z_top + 0.5) & (np.abs(u) < 75) & (np.abs(v) < 12)
    zb = np.arange(z_top + 0.5, z_wall + 0.5, 0.5)
    areas = []
    for k in range(1, len(bins)):
        q = s2 & (u >= bins[k - 1]) & (u < bins[k])
        iz = np.digitize(z[q], zb)
        wz = [np.ptp(v[q][iz == j]) if (iz == j).sum() > 3 else 0.0 for j in range(1, len(zb))]
        if (iz > 0).sum() > 200:
            areas.append(0.5 * np.sum(wz) + 0.5 * wz[0])       # plus the first 0.5 mm above the plate
    return (float(np.median(w)), float(np.percentile(w, 10)), float(np.percentile(w, 90)), float(z_wall - z_top),
            float(np.median(areas)))


def landing(fields):
    d = np.load(fields)
    b, lay, lt, x = d["born"], d["layer"], d["landing_temperature"], d["x"]
    xc = 0.5 * (x[b.any(axis=(1, 2))].min() + x[b.any(axis=(1, 2))].max())
    sel = b & (np.abs(x - xc) < 0.05)[:, None, None] & (lay >= 1)
    per_layer = [float(np.nanmean(lt[sel & (lay == k)])) for k in range(1, int(lay[b].max()) + 1) if (sel & (lay == k)).any()]
    return float(np.nanmean(lt[sel])) - 273.15, [t - 273.15 for t in per_layer]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("PIONEER_ROOT", "."), "5. METROLOGY"))
    ap.add_argument("--fields-dir", default=os.path.join(HERE, "..", "validation_pioneer_timing", "results_fields"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    proc = Process(current=131.0, voltage=13.4, wire_feed_speed=4.0 / 60, wire_diameter=1.2e-3, travel_speed=0.010)
    bead = BeadModel.from_process(proc)
    model = dict(bead_area_mm2=proc.bead_area * 1e6, bead_width_mm=bead.width * 1e3, bead_height_mm=bead.height * 1e3,
                 layer_height_cad_width_mm=bead.layer_height_wall(0.005) * 1e3,
                 layer_height_own_width_mm=bead.layer_height_wall() * 1e3)
    meas = pd.read_excel(os.path.join(a.root, "WALLSpecimensMeasurements.xlsx"), header=None)
    rows = []
    for d in DWELLS:
        r = meas[meas[1] == f"M1_{d}"].iloc[0]
        H, h = float(r[3]), float(r[4])
        w, w10, w90, Hs, Asec = wall_width(os.path.join(a.root, "M1", f"M1_{d}", f"M1_{d}_Free.stl"))
        f = os.path.join(a.fields_dir, f"M1_{d}_A_v2mm_L32_fields.npz")
        Tl = landing(f)[0] if os.path.exists(f) else np.nan
        rows.append(dict(wall=f"M1_{d}", dwell_s=d, wall_height_measured_mm=H, wall_height_scan_mm=Hs, layer_height_measured_mm=h,
                         wall_width_scan_mm=w, wall_width_scan_p10_mm=w10, wall_width_scan_p90_mm=w90,
                         layer_height_model_cad_width_mm=model["layer_height_cad_width_mm"],
                         layer_height_model_scan_width_mm=proc.bead_area * 1e6 / (0.9 * w),
                         error_cad_width_mm=model["layer_height_cad_width_mm"] - h,
                         implied_area_h_times_0p9w_mm2=h * 0.9 * w, implied_area_h_times_w_mm2=h * w,
                         section_area_scan_mm2=Asec, area_per_layer_scan_mm2=Asec / 32,
                         area_per_layer_model_mm2=proc.bead_area * 1e6,
                         effective_width_section_over_height_mm=Asec / Hs,
                         landing_temperature_model_C=Tl))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "layer_height.csv"), index=False, float_format="%.4f")
    json.dump(dict(model=model, rows=rows), open(os.path.join(a.out, "layer_height.json"), "w"), indent=1)
    print(model)

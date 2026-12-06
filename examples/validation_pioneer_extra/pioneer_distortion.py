"""Blind prediction of the plate bow of the PIONEER M1 walls with the inherent-strain model.

Settings are those of the Ding blind test (examples/validation_ding_wall/ding_blind.py, case
"new_longitudinal"), the convention adopted in version 0.7; nothing is fitted here:
- deposit: thermal shrinkage from 1273 K to 297 K along the bead only, yield cap on;
- plate: plastic strain from the thermal model's peak temperature, along the bead only;
- E 206 GPa, nu 0.29, CTE 1.2e-5 1/K, yield 450 MPa deposit (datasheet: 440 MPa, as welded,
  M21) and 350 MPa plate (plate grade not documented; Ding value kept).
Geometry: CAD plate 250 x 150 x 12 mm, wall 185 x 5 x 50 mm, wall centred.
Clamp: "corners" (four toe clamps at the plate corners, seen in the Clamping scans; the fixture is
not documented). "bottom" (whole underside held during the build) as sensitivity.
Peak temperature: <wall>_A_v2mm_L32_fields.npz from pioneer_timing.py --save-fields (nominal timing,
frozen thermal settings).

Bow is measured on the result exactly as on the scans (metrology_bow.py): parabola fitted to the
top-surface height of the plate in strips 3-10 mm from each long edge and 12-22 mm beside the
wall; sagitta = c (L/2)^2 with L = 250 mm.
"""
import argparse, json, os, time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from openwaam import get_material
from openwaam.partscale import InherentStrainModel

HERE = os.path.dirname(os.path.abspath(__file__))
E, NU, CTE, SY_F, SY_P = 206e9, 0.29, 1.2e-5, 450e6, 350e6
T_CUT, T_REF = 1273.0, 297.0
L, W, T = 0.250, 0.150, 0.012                 # plate
LW, BW, H = 0.185, 0.005, 0.050               # wall (CAD)
mat = get_material("ER70S-6").with_(youngs=E, poisson=NU, yield_stress=SY_F, cte=CTE)


def sagitta(xn, zn, x0, x1):
    """Parabola through z(x) over the plate length; returns sagitta (m) at the plate ends."""
    p = np.polyfit(xn, zn, 2)
    return float(p[0] * (0.5 * (x1 - x0)) ** 2)


def run(fields, clamp="corners", dx=0.005, dy=0.0025, dz=0.002, plate_zone=True, verbose=True):
    d = np.load(fields)
    Tp, xa, ya, za = d["Tpeak_all"], d["x_all"], d["y_all"], d["z_all"]
    org = d["origin"].astype(float)
    x0 = org[0]; y0 = -W / 2; z0 = -T                 # plate corner in the thermal frame
    nx, ny, nzp, nw = round(L / dx), round(W / dy), round(T / dz), round(H / dz)
    xw0 = round((0.0 - x0) / dx); nxw = round(LW / dx)          # wall starts at x = 0 in the thermal frame
    nc = round(BW / dy); c0 = (ny - nc) // 2
    act = np.zeros((nx, ny, nzp + nw), bool); grp = -np.ones(act.shape, int); act[:, :, :nzp] = True
    for k in range(nw):
        act[xw0:xw0 + nxw, c0:c0 + nc, nzp + k] = True; grp[xw0:xw0 + nxw, c0:c0 + nc, nzp + k] = k
    xc = x0 + (np.arange(nx) + 0.5) * dx; yc = y0 + (np.arange(ny) + 0.5) * dy; zc = z0 + (np.arange(nzp) + 0.5) * dz
    sub = None
    if plate_zone:
        f = RegularGridInterpolator((xa, ya, za), Tp, bounds_error=False, fill_value=None)
        X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
        Tel = f(np.stack([X, Y, Z], -1))
        e3 = InherentStrainModel.plastic_strain_from_peak_temperature(Tel, mat, T_cut=T_CUT, T0=T_REF, yield_stress=SY_P)
        e3[..., 1:] = 0.0                                          # along the bead (x) only
        sub = np.zeros(act.shape + (3,)); sub[:, :, :nzp] = e3
    syf = np.full(act.shape, SY_F); syf[:, :, :nzp] = SY_P
    s = InherentStrainModel.thermal_shrinkage(mat, T_cut=T_CUT, T0=T_REF)
    fem = InherentStrainModel(mat, act, grp, (dx, dy, dz), origin=(x0, y0, z0), inherent_strain=(s[0], 0.0, 0.0),
                              substrate_strain=sub, yield_cap=True, yield_field=syf)
    t = time.time(); r = fem.run(clamp=clamp, verbose=verbose)
    w = r.u[:, :, nzp, 2]                                          # top-surface nodes of the plate, released
    wc = r.u_clamped[:, :, nzp, 2] if hasattr(r, "u_clamped") else None
    xn = x0 + np.arange(nx + 1) * dx; yn = y0 + np.arange(ny + 1) * dy
    dist_edge = W / 2 - np.abs(yn)
    strips = {"edge": (dist_edge >= 0.003 - 1e-9) & (dist_edge <= 0.010 + 1e-9),
              "wall": (np.abs(yn) >= 0.012 - 1e-9) & (np.abs(yn) <= 0.022 + 1e-9)}
    out = dict(fields=os.path.basename(fields), clamp=clamp, dx=dx, dy=dy, dz=dz, plate_zone=plate_zone, seconds=round(time.time() - t, 1),
               grid=list(act.shape), elements=int(act.sum()))
    for k, m in strips.items():
        out[f"{k}_sagitta_mm"] = 1e3 * np.mean([sagitta(xn, w[:, j], xn[0], xn[-1]) for j in np.nonzero(m)[0]])
    out["edge_profile_x_mm"] = list(np.round(1e3 * (xn - xn.mean()), 2))
    out["edge_profile_z_mm"] = list(np.round(1e3 * w[:, strips["edge"]].mean(axis=1), 4))
    out["max_abs_u_mm"] = float(1e3 * np.abs(r.u).max())
    out["plate_zone_depth_mm"] = float(1e3 * dz * (sub[nx // 2, :, :, 0] < 0).any(axis=0).sum()) if plate_zone else 0.0
    out["plate_zone_halfwidth_mm"] = float(1e3 * np.abs(yc[(sub[nx // 2, :, nzp - 1, 0] < 0)]).max()) if plate_zone and (sub[nx // 2, :, nzp - 1, 0] < 0).any() else 0.0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields-dir", default=os.path.join(HERE, "..", "validation_pioneer_timing", "results_fields"))
    ap.add_argument("--walls", default="M1_0,M1_30,M1_60,M1_90,M1_120,M1_240")
    ap.add_argument("--tag", default="A_v2mm_L32")
    ap.add_argument("--cases", default="corners,bottom,corners_no_plate_zone")
    ap.add_argument("--out", default=None, help="default results/distortion_<walls>_<cases>.json")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "results", f"distortion_{a.walls.replace(',', '-')}_{a.cases.replace(',', '-')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    allc = {"corners": dict(clamp="corners"), "bottom": dict(clamp="bottom"),
            "corners_no_plate_zone": dict(clamp="corners", plate_zone=False)}
    cases = [(c, allc[c]) for c in a.cases.split(",")]
    for wall in a.walls.split(","):
        f = os.path.join(a.fields_dir, f"{wall}_{a.tag}_fields.npz")
        if not os.path.exists(f):
            print("missing", f); continue
        for name, kw in cases:
            o = run(f, **kw); res[f"{wall}_{name}"] = o
            print(f"{wall} {name}: edge sagitta {o['edge_sagitta_mm']:+.2f} mm, beside wall {o['wall_sagitta_mm']:+.2f} mm, "
                  f"zone {o['plate_zone_halfwidth_mm']:.0f} x {o['plate_zone_depth_mm']:.0f} mm, {o['seconds']} s", flush=True)
            json.dump(res, open(out, "w"), indent=1)

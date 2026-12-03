"""Blind rerun of the Ding / NAFEMS four-layer wall with the upgraded inherent-strain model:
plate shrinkage zone from the thermal model's peak temperature, yield cap on. No parameter is fitted to the distortion."""
import numpy as np, json, sys, time
from openwaam import get_material
from openwaam.partscale import InherentStrainModel
E, NU, CTE, SY_F, SY_P = 206e9, 0.29, 1.2e-5, 450e6, 350e6          # benchmark table, 20 C
mat = get_material("ER70S-6").with_(youngs=E, poisson=NU, yield_stress=SY_F, cte=CTE)
L, W, T, NL = 0.500, 0.060, 0.012, 4
def run(tfile, dx=0.010, dy=0.0025, dz=0.002, plate_zone=True, cap=True, layers=NL, thermal=True, longitudinal=False):
    d = np.load(tfile); Tp, yv, zv, ns = d["Tpeak"], d["y"], d["z"], int(d["nsub"])
    nx, ny, nzp = round(L / dx), round(W / dy), round(T / dz)
    nc = round(0.005 / dy); c0 = (ny - nc) // 2
    per = round(0.002 / dz); nl = layers * per                      # elements per 2 mm layer
    act = np.zeros((nx, ny, nzp + nl), bool); grp = -np.ones(act.shape, int); act[:, :, :nzp] = True
    for k in range(nl):
        act[:, c0:c0 + nc, nzp + k] = True; grp[:, c0:c0 + nc, nzp + k] = k // per
    # peak temperature of the plate, averaged from the 1 mm thermal voxels onto the mechanical elements
    yc = (np.arange(ny) + 0.5) * dy - W / 2; zc = (np.arange(nzp) + 0.5) * dz - T        # plate top at z = 0
    ythermal = yv - 0.5 * (yv[0] + yv[-1]); zthermal = zv[:ns] - (zv[ns - 1] + 0.5 * (zv[1] - zv[0]))
    Tel = np.zeros((ny, nzp))
    for j in range(ny):
        for k in range(nzp):
            m = (np.abs(ythermal[:, None] - yc[j]) <= dy / 2 + 1e-9) & (np.abs(zthermal[None, :] - zc[k]) <= dz / 2 + 1e-9)
            Tel[j, k] = Tp[:, :ns][m].mean()
    sub = None
    if plate_zone:
        e3 = InherentStrainModel.plastic_strain_from_peak_temperature(Tel, mat, T_cut=1273.0, T0=297.0, yield_stress=SY_P)
        if longitudinal: e3[..., 1:] = 0.0                  # plastic strain along the bead only
        sub = np.zeros(act.shape + (3,)); sub[:, :, :nzp] = e3[None]
    syf = np.full(act.shape, SY_F); syf[:, :, :nzp] = SY_P
    strain = InherentStrainModel.thermal_shrinkage(mat, T_cut=1273.0, T0=297.0) if thermal else None
    if thermal and longitudinal: strain = (strain[0], 0.0, 0.0)
    fem = InherentStrainModel(mat, act, grp, (dx, dy, dz), inherent_strain=strain, substrate_strain=sub, yield_cap=cap, yield_field=syf)
    t = time.time(); r = fem.run(clamp="bottom")
    w = r.u[:, :, 0, 2]; x = np.arange(nx + 1) * dx
    e1, e2 = w[:, 0], w[:, -1]; edge = 0.5 * (e1 + e2); edge = edge - edge.min()
    i = nx // 2
    out = dict(dx=dx, dy=dy, dz=dz, plate_zone=plate_zone, cap=cap, layers=layers, bow_mm=float(1e3 * (edge.max() - edge.min())),
               zone_halfwidth_mm=float(1e3 * np.abs(yc[(sub[0, :, nzp - 1, 0] < 0)]).max()) if plate_zone and (sub[..., 0] < 0).any() else 0.0,
               zone_depth_mm=float(1e3 * dz * (sub[0, :, :, 0] < 0).any(axis=0).sum()) if plate_zone else 0.0,
               sx_wall_released_MPa=[float(v) for v in r.stress[i, c0:c0 + nc, nzp:, 0].mean(axis=0) / 1e6],
               sx_wall_clamped_MPa=[float(v) for v in r.stress_clamped[i, c0:c0 + nc, nzp:, 0].mean(axis=0) / 1e6],
               sx_plate_top_released_MPa=[float(v) for v in r.stress[i, :, nzp - 1, 0] / 1e6], sx_plate_2mm_released_MPa=[float(v) for v in r.stress[i, :, nzp - 1 - (per if per > 1 else 0), 0] / 1e6], y_mm=[float(v) for v in 1e3 * yc],
               vm_max_over_yield=float((r.von_mises(r.stress_clamped)[act] / syf[act]).max()), seconds=round(time.time() - t, 1))
    return out, x, edge
if __name__ == "__main__":
    tf = "ding_tpeak.npz"; res = {}
    cases = [("old_default", dict(plate_zone=False, cap=False, thermal=False)), ("new_isotropic", dict()), ("new_longitudinal", dict(longitudinal=True)),
             ("new_longitudinal_no_plate_zone", dict(longitudinal=True, plate_zone=False)),
             ("new_longitudinal_fine", dict(longitudinal=True, dx=0.010, dy=0.00125, dz=0.001)),
             ("L1", dict(longitudinal=True, layers=1)), ("L2", dict(longitudinal=True, layers=2)), ("L3", dict(longitudinal=True, layers=3)), ("L20", dict(longitudinal=True, layers=20))]
    for name, kw in cases:
        o, x, e = run(tf, **kw); res[name] = o; np.savez(f"ding_final_{name}.npz", x=x, edge=e)
        print(name, "bow", round(o["bow_mm"], 2), "mm, zone", o["zone_halfwidth_mm"], "x", o["zone_depth_mm"], "s", o["seconds"], flush=True)
        json.dump(res, open("ding_final.json", "w"), indent=1)

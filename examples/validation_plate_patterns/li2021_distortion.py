"""Distortion of the deposition-pattern experiment of Li et al., Metals 11 (2021) 485,
with the inherent-strain model: strain along the bead, bead by bead, for beads in any direction.

Measured (their Fig. 6 and Table 4):
  in the fixture, rise of the free end after three layers: 16.56 mm (raster in sequence),
  13.03 mm (raster from both sides), about 10.9 mm (rings, inside out), about 5.7 mm (rings, outside in);
  released, S = sum over 36 underside points of the distance to their best plane:
  90.4, 54.92, 30.54 and 28.38 mm.
usage: li2021_distortion.py <thermal npz dir> <out.json> [variant ...]   (CASES=13 limits the patterns)
"""
import json, os, sys, time
import numpy as np
from openwaam import get_material
from openwaam.partscale import InherentStrainModel

PITCH, SIDE = 5.75e-3, 80.5e-3
E, NU, CTE, SY_PLATE = 206e9, 0.29, 1.3e-5, 345e6       # cte as the paper gives it for H13; Q345 plate
MEASURED = {1: dict(free_end_mm=16.56, S_mm=90.4), 2: dict(free_end_mm=13.03, S_mm=54.92),
            3: dict(free_end_mm=10.9, S_mm=30.54), 4: dict(free_end_mm=5.7, S_mm=28.38)}
NAMES = {1: "raster, in sequence", 2: "raster, from both sides", 3: "rings, inside out", 4: "rings, outside in"}


def pass_and_direction(case, X, Y):
    """Order of the pass that lays the metal at (X, Y) within a layer, and the direction of that bead."""
    if case in (1, 2):
        row = np.clip(np.floor((Y + SIDE / 2) / PITCH).astype(int), 0, 13)
        order = list(range(14)) if case == 1 else [v for pair in zip(range(13, 6, -1), range(0, 7)) for v in pair]
        rank = np.argsort(order)[row]
        d = np.zeros(X.shape + (3,)); d[..., 0] = 1.0
        return rank, d, 14
    ring = np.clip(np.floor(np.maximum(np.abs(X), np.abs(Y)) / PITCH).astype(int), 0, 6)
    rank = ring if case == 3 else 6 - ring
    d = np.zeros(X.shape + (3,))
    side = np.abs(X) > np.abs(Y)                         # on a left or right side the bead runs along y
    d[..., 1] = side; d[..., 0] = ~side
    return rank, d, 7


def run(case, tdir, mode="along", sy_deposit=1000e6, plate_zone=True, per_pass=True, coarsen=2,
        f_long=None, f_trans=None, f_vert=None, T_cut=1273.0, zone_scale=1.0):
    """f_long, f_trans, f_vert: fractions of the thermal shrinkage applied along the bead, across it in the
    plane, and vertically (overrides mode). zone_scale multiplies the plastic strain of the plate."""
    th = np.load(f"{tdir}/th{case}.npz")
    c = coarsen
    act_t = th["active"]; ns = int(th["nsub"]); d = th["d"] * np.array([c, c, 1])
    nx, ny, nz = act_t.shape[0] // c, act_t.shape[1] // c, act_t.shape[2]
    blk = lambda a: a[:nx * c, :ny * c].reshape(nx, c, ny, c, -1).mean(axis=(1, 3))
    act = blk(act_t.astype(float)) >= 0.5
    Tp = blk(th["Tpeak"])                                  # (nx, ny, ns)
    xc = blk(np.broadcast_to(th["x"][:, None, None], act_t.shape[:2] + (1,)))[..., 0]
    yc = blk(np.broadcast_to(th["y"][None, :, None], act_t.shape[:2] + (1,)))[..., 0]
    xc -= 0.5 * (th["x"][0] + th["x"][-1]); yc -= 0.5 * (th["y"][0] + th["y"][-1])     # origin at the plate centre
    rank, dirn, npass = pass_and_direction(case, xc, yc)
    per_layer = (nz - ns) // 3
    layer = (np.arange(nz) - ns) // per_layer
    grp = -np.ones(act.shape, int)
    for k in range(ns, nz):
        grp[:, :, k] = layer[k] * npass + rank if per_pass else layer[k]
    grp[~act] = -1; grp[:, :, :ns] = -1
    mat = get_material("ER70S-6").with_(youngs=E, poisson=NU, cte=CTE, yield_stress=sy_deposit)
    e_dep = InherentStrainModel.thermal_shrinkage(mat, T_cut=T_cut, T0=298.0)[0]
    D3 = np.broadcast_to(dirn[:, :, None, :], act.shape + (3,))
    if f_long is None:
        f_long, f_trans, f_vert = (1.0, 0.0, 0.0) if mode == "along" else (1.0, 1.0, 1.0)
    T3 = np.stack([-D3[..., 1], D3[..., 0], np.zeros(act.shape)], axis=-1)         # across the bead, in the plane
    Z3 = np.zeros(act.shape + (3,)); Z3[..., 2] = 1.0
    aniso = lambda e: (InherentStrainModel.along_direction(f_long * e, D3) + InherentStrainModel.along_direction(f_trans * e, T3)
                       + InherentStrainModel.along_direction(f_vert * e, Z3))
    strain = aniso(e_dep)
    sub = None
    if plate_zone:
        e3 = zone_scale * InherentStrainModel.plastic_strain_from_peak_temperature(Tp, mat, T_cut=T_cut, T0=298.0, yield_stress=SY_PLATE)
        sub = np.zeros(act.shape + (6,))
        Dp = np.broadcast_to(dirn[:, :, None, :], Tp.shape + (3,))
        Tpd = np.stack([-Dp[..., 1], Dp[..., 0], np.zeros(Tp.shape)], axis=-1)
        Zp = np.zeros(Tp.shape + (3,)); Zp[..., 2] = 1.0
        # in the plane as for the deposit; through the thickness whatever keeps the volume
        sub[:, :, :ns] = (InherentStrainModel.along_direction(f_long * e3[..., 0], Dp) + InherentStrainModel.along_direction(f_trans * e3[..., 0], Tpd)
                          + InherentStrainModel.along_direction(-(f_long + f_trans) * e3[..., 0], Zp))
    sy = np.full(act.shape, sy_deposit); sy[:, :, :ns] = SY_PLATE
    fem = InherentStrainModel(mat, act, grp, d, inherent_strain=strain, substrate_strain=sub, yield_cap=True, yield_field=sy)
    # fixture: the edge towards -y, 100 mm wide, about 7 mm deep (their Fig. 1)
    xn = (np.arange(nx + 1) - nx / 2) * d[0]; yn = (np.arange(ny + 1) - ny / 2) * d[1]
    clamp = np.zeros((nx + 1, ny + 1, nz + 1), bool)
    clamp[np.ix_(np.abs(xn) <= 0.050 + 1e-9, yn <= yn[0] + 0.0075, np.arange(ns + 1))] = True
    t0 = time.time()
    held = fem.run(clamp=clamp, release=False)
    i0 = int(np.argmin(np.abs(xn))); j_end = int(np.argmin(np.abs(yn - (yn[-1] - 0.003))))
    free_end = float(held.u[i0, j_end, 0, 2])
    rel = fem.run(clamp=clamp, release=True)
    pts = [(-0.05 + 0.02 * a, -0.05 + 0.02 * b) for a in range(6) for b in range(6)]
    P = np.array([[x, y, rel.u[int(np.argmin(np.abs(xn - x))), int(np.argmin(np.abs(yn - y))), 0, 2]] for x, y in pts])
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    dist = np.abs(A @ coef - P[:, 2]) / np.sqrt(coef[0] ** 2 + coef[1] ** 2 + 1)
    w = rel.u[:, :, 0, 2]
    return dict(case=case, pattern=NAMES[case], mode=mode, f=(f_long, f_trans, f_vert), T_cut=T_cut, zone_scale=zone_scale, sy_deposit_MPa=sy_deposit / 1e6, plate_zone=plate_zone, per_pass=per_pass,
                free_end_in_fixture_mm=1e3 * free_end, S_mm=1e3 * float(dist.sum()), released_range_mm=1e3 * float(w.max() - w.min()),
                steps=int(len(np.unique(grp[grp >= 0]))), elements=int(act.sum()), seconds=round(time.time() - t0, 1),
                measured=MEASURED[case]), 1e3 * (A @ coef - P[:, 2]).reshape(6, 6)


if __name__ == "__main__":
    tdir, out = sys.argv[1], sys.argv[2]
    variants = sys.argv[3:] or ["along"]
    res = []
    for v in variants:
        kw = dict(tuned=dict(per_pass=False, f_long=0.35, f_trans=1.5, f_vert=0.0), along=dict(mode="along"), isotropic=dict(mode="isotropic"), along_soft=dict(mode="along", sy_deposit=450e6),
                  isotropic_soft=dict(mode="isotropic", sy_deposit=450e6), along_layerwise=dict(mode="along", per_pass=False),
                  along_no_plate=dict(mode="along", plate_zone=False))[v]
        for case in [int(c) for c in os.environ.get('CASES', '1234')]:
            r, grid = run(case, tdir, **kw); r["variant"] = v; r["deviation_from_plane_mm"] = grid.round(3).tolist(); res.append(r)
            print(f"{v:16s} case {case} ({r['pattern']:24s}): free end {r['free_end_in_fixture_mm']:+7.2f} mm (measured {r['measured']['free_end_mm']}),"
                  f" S {r['S_mm']:6.1f} mm (measured {r['measured']['S_mm']}), {r['steps']} steps, {r['seconds']} s", flush=True)
            json.dump(res, open(out, "w"), indent=1)

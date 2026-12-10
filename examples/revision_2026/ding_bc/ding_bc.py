"""Phase G: mechanical boundary-condition ablation on the Ding / NAFEMS wall (PREREGISTRATION_REVISION.md,
phase G and amendment 9). Same thermal history and the same inherent-strain setting as the manuscript
(examples/validation_ding_wall/ding_blind.py, 'new_longitudinal'); only the mechanical boundary changes.

Boundaries:
  bottom             whole underside held, released after the build (manuscript setting)
  six_clamps         declared approximation of the six clamps: three per long edge at x = 25, 250, 475 mm,
                     each a 30 mm (x) x 15 mm (y) patch at the edge, all nodes through the plate thickness;
                     released after the build
  corners            the solver's four bottom-corner regions; released after the build
  bottom_no_release  whole underside held and never released (stress in the fixture; bow is zero by construction)

Usage: ding_bc.py <tpeak.npz> <out_dir>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "validation_ding_wall"))
import ding_blind as DB  # noqa: E402
from openwaam.partscale import InherentStrainModel  # noqa: E402

_orig_run = InherentStrainModel.run
STATE = {"bc": "bottom", "last": None}


def six_clamp_mask(fem):
    nn = fem.nn                                           # nodes (ex+1, ey+1, ez+1)
    dx, dy, dz = fem.d
    x = np.arange(nn[0]) * dx; y = np.arange(nn[1]) * dy; z = np.arange(nn[2]) * dz
    nzp = round(DB.T / dz)
    m = np.zeros(nn, bool)
    for xc in (0.025, 0.250, 0.475):
        ix = np.abs(x - xc) <= 0.015 + 1e-9
        for edge in (y <= 0.015 + 1e-9, y >= y[-1] - 0.015 - 1e-9):
            m[np.ix_(ix, edge, z <= nzp * dz + 1e-9)] = True
    return m


def patched_run(self, clamp="bottom", verbose=False, release=True):
    bc = STATE["bc"]
    if bc == "bottom":
        r = _orig_run(self, clamp="bottom", verbose=verbose, release=True)
    elif bc == "six_clamps":
        r = _orig_run(self, clamp=six_clamp_mask(self), verbose=verbose, release=True)
    elif bc == "corners":
        r = _orig_run(self, clamp="corners", verbose=verbose, release=True)
    elif bc == "bottom_no_release":
        r = _orig_run(self, clamp="bottom", verbose=verbose, release=False)
    else:
        raise ValueError(bc)
    STATE["last"] = (self, r)
    return r


InherentStrainModel.run = patched_run


def profiles(fem, r, layers, dz=0.002):
    """sigma_x at mid-length: wall (mean over wall width, by height above plate) and plate under the wall
    centre (by depth below plate top), released state."""
    act = fem.active
    nx, ny, nz = act.shape
    nzp = round(DB.T / dz)
    i = nx // 2
    nc = round(0.005 / fem.d[1]); c0 = (ny - nc) // 2
    wall = r.stress[i, c0:c0 + nc, nzp:, 0].mean(axis=0) / 1e6
    zw = (np.arange(nz - nzp) + 0.5) * dz * 1e3
    plate = r.stress[i, c0:c0 + nc, :nzp, 0].mean(axis=0)[::-1] / 1e6       # top first
    zp = (np.arange(nzp) + 0.5) * dz * 1e3
    return dict(wall_z_mm=zw.tolist(), wall_sx_MPa=wall.tolist(), plate_depth_mm=zp.tolist(), plate_sx_MPa=plate.tolist())


def main():
    tf, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    res = {}
    for bc in ("bottom", "six_clamps", "corners", "bottom_no_release"):
        STATE["bc"] = bc
        res[bc] = {}
        for layers in (1, 2, 3, 4, 20):
            o, x, edge = DB.run(tf, longitudinal=True, layers=layers)
            fem, r = STATE["last"]
            o.update(profiles(fem, r, layers))
            o.update(edge_x_mm=(1e3 * x).tolist(), edge_w_mm=(1e3 * edge).tolist())
            res[bc][layers] = o
            print(bc, layers, "bow %.2f mm" % o["bow_mm"], "s", o["seconds"], flush=True)
            json.dump(res, open(os.path.join(out, "ding_bc.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

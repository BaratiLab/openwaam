"""Phase E: melt-pool grid and recycling study on the three Elsokaty beads, current defaults
(PREREGISTRATION_REVISION.md, phase E and amendment 7).

Setup and frozen-section measurement are those of examples/validation_beads/bead_run.py (neutral wetting,
contact angle 90). OpenWAAM itself is not changed. Recycling is instrumented by replacing, in this process
only, meltpool.kernels.remove_flotsam with a copy that applies exactly the same rule and also returns the
number of cells it cleared (the solver calls it through the module attribute).

Usage: bead_grid.py <bead 1|2|3> <h_mm> <recycle on|off> <out_dir>
"""
import json
import os
import sys
import time

import numpy as np
from numba import njit

import openwaam.meltpool.kernels as K
import openwaam.meltpool.solver as S  # noqa: F401  (solver calls K.remove_flotsam through the module)
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim

BEADS = {1: dict(V=17.8, I=164, wfs=4.0, ts=11.0, t=2.2, lx=0.037, ly=0.0064, w=5.0, h=1.6),
         2: dict(V=17.8, I=164, wfs=4.0, ts=6.0, t=3.2, lx=0.0328, ly=0.0072, w=7.0, h=2.2),
         3: dict(V=19.0, I=190, wfs=4.7, ts=5.0, t=3.6, lx=0.0312, ly=0.0084, w=9.0, h=3.0)}

COUNT = {"calls": 0, "calls_nonzero": 0, "cells": 0, "volume_cells": 0.0}


@njit(cache=True)
def _flotsam_count(alpha, E, T, mat, rho_g, cp_g):
    nx, ny, nz = alpha.shape
    removed = 0.0
    n = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = alpha[i, j, k]
                if a > 0.0 and a <= 0.5 and not K._attached(alpha, i, j, k):
                    E[i, j, k] -= a * (mat[0] * K.h_metal(T[i, j, k], mat) - rho_g * cp_g * T[i, j, k])
                    alpha[i, j, k] = 0.0
                    removed += a
                    n += 1
    return removed, n


def counting_remove_flotsam(alpha, E, T, mat, rho_g, cp_g):
    rem, n = _flotsam_count(alpha, E, T, mat, rho_g, cp_g)
    COUNT["calls"] += 1
    COUNT["calls_nonzero"] += n > 0
    COUNT["cells"] += int(n)
    COUNT["volume_cells"] += float(rem)
    return rem


K.remove_flotsam = counting_remove_flotsam


def main():
    n, hmm, rec, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
    hh = hmm * 1e-3
    b = BEADS[n]
    mat = get_material("ER70S-6")
    proc = Process(current=b["I"], voltage=b["V"], efficiency=0.8, wire_feed_speed=b["wfs"] / 60,
                   wire_diameter=0.0012, travel_speed=b["ts"] * 1e-3)
    r = lambda v: round(v / hh) * hh
    cfg = MeltPoolConfig(h=hh, lx=r(b["lx"]), ly=r(b["ly"]), lz=r(0.0112), substrate_thickness=r(0.0048),
                         torch_x0=0.005, wetting="neutral", contact_angle=90.0, remove_flotsam=(rec == "on"))
    sim = MeltPoolSim(mat, proc, cfg)
    h3 = hh ** 3
    v0 = float(sim.interior(sim.alpha).sum() * h3)
    t0 = time.time()
    status = "ok"
    try:
        sim.run(b["t"], verbose=False, log_every=200)
    except Exception as e:                       # an unstable run is a result (plan, phase E)
        status = f"failed: {type(e).__name__}: {e}"
    a = sim.interior(sim.alpha); T = sim.interior(sim.T); ks = sim.k_substrate
    rows = []
    for i in range(int((cfg.torch_x0 + 3e-3) / hh), sim.nx):
        metal = a[i] > 0.5
        if not metal[:, ks:].any():
            continue
        if T[i][metal].max() >= mat.T_solidus:
            continue
        above = a[i, :, ks:].sum(axis=1) * hh
        rows.append((i * hh, above.max(), 2 * (above > 0.5 * hh).sum() * hh, 2 * above.sum() * hh))
    rows = np.array(rows)
    hist = sim.history
    v_metal = float(a.sum() * h3)
    fed = float(proc.volume_rate * sim.t) if hasattr(proc, "volume_rate") else None
    m = sim.bead_metrics() if len(rows) else {}
    res = dict(bead=n, h_mm=hmm, recycle=rec, status=status, t_end_s=sim.t, nstep=sim.nstep,
               grid=[int(sim.nx), int(sim.ny), int(sim.nz)], seconds=round(time.time() - t0),
               numba_threads=os.environ.get("NUMBA_NUM_THREADS"),
               measured=dict(width=b["w"], height=b["h"], width_unc=0.5, height_unc=0.2),
               frozen_sections=len(rows),
               width_mm=float(1e3 * rows[:, 2].mean()) if len(rows) else None,
               height_mm=float(1e3 * rows[:, 1].mean()) if len(rows) else None,
               width_sd=float(1e3 * rows[:, 2].std()) if len(rows) else None,
               height_sd=float(1e3 * rows[:, 1].std()) if len(rows) else None,
               area_mm2=float(1e6 * rows[:, 3].mean()) if len(rows) else None,
               fed_area_mm2=float(1e6 * proc.bead_area),
               penetration_mm=float(1e3 * m["penetration"]) if "penetration" in m else None,
               u_pool_max_m_s=float(max((d["u_pool_max"] for d in hist), default=np.nan)),
               volume_initial_mm3=v0 * 1e9, volume_final_mm3=v_metal * 1e9,
               volume_fed_mm3=fed * 1e9 if fed is not None else None,
               volume_balance_error_pct=(100 * ((v_metal - v0) - fed) / fed) if fed else None,
               recycled_cumulative_mm3=float(sim.volume_recycled * 1e9),
               recycled_cumulative_pct_of_fed=(100 * sim.volume_recycled / fed) if fed else None,
               recycle_calls=COUNT["calls"], recycle_calls_nonzero=COUNT["calls_nonzero"],
               recycle_cells_cleared=COUNT["cells"],
               recycle_volume_counter_mm3=COUNT["volume_cells"] * h3 * 1e9,
               n_droplets=int(getattr(sim, "n_droplets", -1)))
    os.makedirs(out, exist_ok=True)
    tag = f"bead{n}_h{hmm:g}_rec{rec}"
    json.dump(res, open(os.path.join(out, tag + ".json"), "w"), indent=1)
    np.save(os.path.join(out, tag + "_sections.npy"), rows)
    print(json.dumps({k: res[k] for k in ("bead", "h_mm", "recycle", "status", "width_mm", "height_mm",
                                          "recycled_cumulative_pct_of_fed", "seconds")}), flush=True)


if __name__ == "__main__":
    main()

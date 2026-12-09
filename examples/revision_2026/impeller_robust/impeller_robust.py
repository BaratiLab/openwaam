"""Phase H: does the alloy ordering of interpass waiting time on the impeller survive plausible uncertainty
in heat input and fixture heat loss? (PREREGISTRATION_REVISION.md, phase H and amendment 8)

Trajectory, process and thermal settings are those of examples/impeller/thermal.py (plan.pkl from
`plan.py 0`, one common process for all alloys: 140 A x 18 V x eta 0.75, pool conductivity factor 3,
12 mm plate 260 x 260 mm, interpass 200 C, max wait 3600 s, 900 s final cooling). Varied: alloy, arc
power multiplier (applied to the efficiency), fixture coefficient h_base, voxel.

Usage: impeller_robust.py <alloy> <power_mult> <h_base> <voxel_m> <out_dir>
"""
import dataclasses
import json
import os
import pickle
import sys
import time

import numpy as np

from openwaam import get_material
from openwaam.partscale import ThermalConfig, ThermalModel

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "..", "..", "impeller", "plan.pkl")
LIMIT = 473.15
HUB = (0.030, 0.0, 0.020)
PROBES = {"hub core": HUB, "back plate rim": (0.090, 0.0, 0.002), "nose": (0.016, 0.0, 0.066),
          "build plate": (0.115, 0.0, -0.004)}


def main():
    alloy, pm, hb, vox, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    P = pickle.load(open(PLAN, "rb"))
    traj, lh, so, proc = P["traj"], P["lh"], P["so"], P["proc"]
    proc = dataclasses.replace(proc, efficiency=proc.efficiency * pm)
    mat = get_material(alloy)
    mat = dataclasses.replace(mat, k_liquid=mat.k_liquid * 3.0)
    cfg = ThermalConfig(voxel=vox, substrate_thickness=12e-3, substrate_size=(0.26, 0.26), final_cooling=900.0,
                        interpass_temperature=LIMIT, interpass_max_wait=3600.0, monitor_dt=2.0, h_base=hb,
                        probes=PROBES)
    m = ThermalModel(mat, proc, traj, so, lh, cfg)
    t0 = time.time()
    m.run(t_end=traj.duration + cfg.final_cooling, verbose=False)
    # the model extends the end time by the waits it inserts; finish the build if it has not
    while m.t < traj.duration + cfg.final_cooling + m.t_shift - 1e-9:
        m.run(t_end=traj.duration + cfg.final_cooling + m.t_shift, verbose=False)
    s = m.summary()
    hub = np.array(m.probe_T["hub core"], dtype=float)
    above = hub > LIMIT
    reheats = int(np.sum(above[1:] & ~above[:-1]))
    waits = s["interpass_wait"]
    res = dict(alloy=alloy, power_mult=pm, h_base=hb, voxel=vox, net_power_W=proc.power,
               total_wait_s=float(s["total_interpass_wait"]), build_duration_s=float(traj.duration + s["total_interpass_wait"]),
               n_layers_waited=int(sum(v > 0 for v in waits.values())), wait_per_layer_s=waits,
               max_wait_s=float(max(waits.values(), default=0.0)),
               hit_max_wait=bool(any(v >= cfg.interpass_max_wait - 1e-6 for v in waits.values())),
               hub_reheats_above_200C=reheats,
               probe_max_K={k: float(np.nanmax(np.array(v, dtype=float))) for k, v in m.probe_T.items()},
               grid=[m.nx, m.ny, m.nz], dt=m.dt, wall_clock_s=time.time() - t0,
               numba_threads=os.environ.get("NUMBA_NUM_THREADS"))
    os.makedirs(out, exist_ok=True)
    tag = f"{alloy}_p{pm:g}_hb{hb:g}_v{vox*1e3:g}mm"
    json.dump(res, open(os.path.join(out, tag + ".json"), "w"), indent=1, default=float)
    print(tag, "total wait %.0f s" % res["total_wait_s"], "wall %.0f s" % res["wall_clock_s"], flush=True)


if __name__ == "__main__":
    main()

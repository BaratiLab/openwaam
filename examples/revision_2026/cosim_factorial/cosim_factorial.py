"""Phase F: arm / current-law / height-controller factorial on the weave-bead co-simulation, current
melt-pool defaults (PREREGISTRATION_REVISION.md, phase F and amendment 10).

Case set-up is openwaam/cases/cosim_weave_bead.yaml without its two legacy mushy-zone lines
(ER70S-6, 164 A, 17.8 V, eta 0.8, 4 m/min, 1.2 mm, 8 mm/s; 2 mm 3 Hz weave over 12 mm; 1.5 s;
IRB 2600 with the part at (1.0, 0, 0.35); CTWD set-point 15 mm).

  R0  commanded path (robot_dynamics none), constant current, controller off
  R1  commanded path, quasi-static wire-melting current law, controller off
  R2  commanded path, quasi-static law, controller on
  R3  flexible arm, quasi-static law, controller off
  R4  flexible arm, quasi-static law, controller on

Usage: cosim_factorial.py <R0..R4> <h_mm> <out_dir>
"""
import json
import os
import sys
import time

import numpy as np

from openwaam import Process, get_material
from openwaam.cosim import CouplingConfig, RobotMeltPoolCoSim
from openwaam.meltpool import MeltPoolConfig
from openwaam.robot.kinematics import translate

CASES = {"R0": ("none", False, False), "R1": ("none", True, False), "R2": ("none", True, True),
         "R3": ("flexible", True, False), "R4": ("flexible", True, True)}


def main():
    case, hmm, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    dyn, selfreg, hc = CASES[case]
    h = hmm * 1e-3
    r = lambda v: round(v / h) * h
    proc = Process(current=164, voltage=17.8, efficiency=0.8, wire_feed_speed=0.0667, wire_diameter=0.0012,
                   travel_speed=0.008)
    cfg = MeltPoolConfig(h=h, lx=r(0.022), ly=r(0.012), lz=r(0.009), substrate_thickness=r(0.004),
                         torch_x0=0.005, torch_y0=r(0.012) / 2, symmetry_y=False)
    cpl = CouplingConfig(ctwd_set=0.015, robot_dynamics=dyn, self_regulation=selfreg, height_control=hc)
    co = RobotMeltPoolCoSim(get_material("ER70S-6"), proc, cfg, length=0.012, weave_amplitude=0.002,
                            weave_frequency=3.0, arm="abb_irb2600", part_frame=translate(1.0, 0.0, 0.35),
                            coupling=cpl)
    t0 = time.time()
    status = "ok"
    try:
        res = co.run(t_end=1.5, verbose=False)
    except Exception as e:
        status = f"failed: {type(e).__name__}: {e}"
        res = None
    os.makedirs(out, exist_ok=True)
    tag = f"{case}_h{hmm:g}"
    o = dict(case=case, h_mm=hmm, robot_dynamics=dyn, self_regulation=selfreg, height_control=hc, status=status,
             seconds=round(time.time() - t0), numba_threads=os.environ.get("NUMBA_NUM_THREADS"))
    if res is not None:
        s = res.summary
        err = res.tcp - res.cmd
        b = s["bead"]
        o.update(rms_dx_tip_mm=float(1e3 * np.sqrt((err[:, 0] ** 2).mean())),
                 rms_dy_tip_mm=float(1e3 * np.sqrt((err[:, 1] ** 2).mean())),
                 rms_dz_tip_mm=float(1e3 * np.sqrt((err[:, 2] ** 2).mean())),
                 ctwd_mean_mm=float(1e3 * res.ctwd.mean()), ctwd_sd_mm=float(1e3 * res.ctwd.std()),
                 current_mean_A=float(res.current.mean()), current_sd_A=float(res.current.std()),
                 width_mm=float(1e3 * b["width"]), height_mm=float(1e3 * b["height"]),
                 penetration_mm=float(1e3 * b["penetration"]),
                 recycled_cumulative_pct_of_fed=float(100 * s["volume_recycled"] / s["volume_fed"]) if s["volume_fed"] else None,
                 summary=s)
        np.savez_compressed(os.path.join(out, tag + "_series.npz"), t=res.t, cmd=res.cmd, tcp=res.tcp, ctwd=res.ctwd,
                            current=res.current, dz=res.dz, surface=res.surface)
    json.dump(o, open(os.path.join(out, tag + ".json"), "w"), indent=1, default=float)
    print(tag, status, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()
                        if k in ("width_mm", "height_mm", "ctwd_mean_mm", "current_mean_A", "seconds")}, flush=True)
    co.close()


if __name__ == "__main__":
    main()

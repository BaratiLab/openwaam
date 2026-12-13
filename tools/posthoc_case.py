"""Run through override_defaults.py in a fresh, per-job output directory."""
import json
import os
import pickle
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import defect_map
from openwaam import get_material, Process

examples = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(examples / "revision_2026/pioneer_thermal"))
family, case = sys.argv[1:]
started = time.monotonic()
monitor = ThermalModel._monitor


def progress(m, p):
    monitor(m, p)
    if len(m.history["t"]) % 100 == 1:
        Path("progress").write_text(f"{m.t:.1f} {m.traj.duration+m.t_shift:.1f} {time.monotonic()-started:.1f}\n")


ThermalModel._monitor = progress
if family == "impeller":
    with (examples / "impeller/plan.pkl").open("rb") as f:
        plan = pickle.load(f)
    cfg = ThermalConfig(voxel=.003, substrate_thickness=.012, substrate_size=(.26,.26),
                        final_cooling=900., interpass_temperature=473.15, monitor_dt=2.,
                        pool_conductivity_factor=3.)
    m = ThermalModel(get_material(case), plan["proc"], plan["traj"], plan["so"], plan["lh"], cfg)
    initial = m.stored_energy()
    m.run(verbose=False)
    result = dict(summary=m.summary(), defects=defect_map(m.fields()).summary(), warnings=m.warnings,
                  energy_residual=(m.stored_energy()-initial+m.energy_lost-m._debt-m.energy_in)/m.energy_in,
                  T_boil=m.mat.T_boil, seconds=time.monotonic()-started)
elif family == "dellarre":
    import dellarre_d2 as d
    d.OUT_RUNS = os.getcwd()
    P = Process().arc_power_W
    d.run(case, P, .002)
    land = d.landing_per_layer(next(Path.cwd().glob("*fields.npz")))
    result = dict(power=P, efficiency=d.process(P).efficiency, h_base=ThermalConfig().h_base,
                  T_K=np.mean([land[j] for j in range(10,43)]), layers=land)
elif family == "pioneer":
    import run_thermal as r
    import metrics
    tag = r.run(case,"C",Process().efficiency,ThermalConfig().h_base,.002,os.getcwd(),True)
    fields = dict(np.load(tag+"_fields.npz"))
    result = {probe:metrics.evaluate(case, tag+".csv", probe) for probe in ("V","S")}
    result.update(defects=defect_map(fields).summary(),
                  landing_K=float(np.nanmean(fields["landing_temperature"][fields["born"]])))
elif family == "elsokaty":
    sys.argv = ["bead_run.py", case, "0.4"]
    runpy.run_path(str(examples / "validation_beads/bead_run.py"), run_name="__main__")
    result = json.loads(next(Path.cwd().glob("bead*.json")).read_text())
else:
    raise ValueError(family)
Path("result.json").write_text(json.dumps(result, indent=2, default=float))

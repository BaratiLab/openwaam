"""Baseline build of the impeller in one alloy: thermal history, maps, defect indicators."""
import sys, json, pickle, time, numpy as np
from openwaam import Process, get_material
from openwaam.parts import Impeller
from openwaam.workflow import plan_build, thermal_history
from openwaam.defects import assess, criteria_for
name, vox, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
import dataclasses
proc = dataclasses.replace(proc, current=round(float(proc.equilibrium_current(0.012))))   # the current this wire feed draws: 157 A
crit = criteria_for(name)
fp = {k: v for k, v in (("hub", kw.get("hub_power", 1.0)), ("blade", kw.get("blade_power", 1.0))) if v != 1.0}
plan = plan_build(Impeller(), proc, arm=None, feature_power=fp)
imp = plan.part
def bl(r, z, b=0):
    th = imp.blade_starts()[b][0] + imp.theta(r, z); return (r*np.cos(th), r*np.sin(th), z)
probes = {"back plate rim": (0.090, 0.0, 0.002), "hub core": (0.030, 0.0, 0.020), "blade exit": bl(0.088, 0.012),
          "blade leading edge": bl(0.045, 0.054), "nose": (0.016, 0.0, 0.066)}
t0 = time.time()
m = thermal_history(plan, name, voxel=vox, interpass_temperature=kw.get("interpass", 473.15), T_critical=crit.T_critical, probes=probes)
f = m.fields(); rep = assess(f, crit); s = m.summary()
out = dict(material=name, voxel=vox, settings=kw, wall=time.time()-t0, build_time=m.t - 600.0, wait=m.t_shift, arc_time=plan.trajectory.arc_time(),
           energy_kwh=s["energy_in"]/3.6e6, score=rep.score, fraction=rep.fraction, mean=rep.mean,
           interpass=s["interpass_temperature"], waits=s["interpass_wait"])
json.dump(out, open(f"{tag}.json", "w"), indent=1, default=float)
np.savez_compressed(f"{tag}_fields.npz", **{k: v for k, v in f.items()}, hist_t=np.array(m.history["t"]),
                    probes=np.array([m.probe_T[k] for k in probes]), probe_names=np.array(list(probes)))
print(tag, "wall", round(out["wall"]), "build h", round(out["build_time"]/3600, 2), "wait min", round(m.t_shift/60), "score", round(rep.score, 4),
      {k: round(v, 4) for k, v in rep.fraction.items()})

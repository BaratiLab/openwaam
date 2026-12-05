"""Tune hub power, blade power and interpass temperature for one alloy on a coarse grid."""
import sys, json, numpy as np
from openwaam import Process
from openwaam.parts import Impeller
from openwaam.workflow import plan_build, thermal_history
from openwaam.defects import assess, criteria_for
from openwaam.tune import coordinate_search
name, vox, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
space = json.loads(sys.argv[4])
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
import dataclasses
proc = dataclasses.replace(proc, current=round(float(proc.equilibrium_current(0.012))))   # the current this wire feed draws: 157 A
crit = criteria_for(name)
def evaluate(s):
    fp = {k: v for k, v in (("hub", s["hub_power"]), ("blade", s["blade_power"])) if v != 1.0}
    plan = plan_build(Impeller(), proc, arm=None, feature_power=fp)
    m = thermal_history(plan, name, voxel=vox, interpass_temperature=s["interpass"], T_critical=crit.T_critical)
    rep = assess(m.fields(), crit)
    info = dict(fraction=rep.fraction, build_h=(m.t - 600) / 3600, wait_min=m.t_shift / 60, energy_kwh=m.energy_in / 3.6e6)
    return rep.score, info
start = dict(hub_power=1.0, blade_power=1.0, interpass=473.15)
best, log = coordinate_search(evaluate, space, start)
json.dump(dict(material=name, voxel=vox, best=best, log=log), open(f"{tag}.json", "w"), indent=1, default=float)
print("BEST", best)

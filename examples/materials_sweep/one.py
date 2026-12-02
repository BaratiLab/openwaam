"""One build of the rib: alloy and arc-power multiplier -> history maps and defect indicators."""
import numpy as np, sys, json, time
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import assess, criteria_for
from openwaam.solids import VoxelSolid
from openwaam.workflow import plan_build
mat_name, power = sys.argv[1], float(sys.argv[2])
wpower = float(sys.argv[3]) if len(sys.argv) > 3 else power       # arc power on single-bead walls, if different
tag = f"{mat_name}_p{int(round(100 * power))}" + (f"w{int(round(100 * wpower))}" if wpower != power else "")
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
s = VoxelSolid(np.load("rec_rib.npy"), 1.5e-3, "rib")
plan = plan_build(s, proc, arm=None, feature_power=None if power == wpower == 1.0 else {"solid": power, "wall": wpower})
mat = get_material(mat_name); crit = criteria_for(mat_name)
kpool = 1.0 if mat_name.startswith("Al") else 3.0       # aluminium's liquid already conducts well; a factor of 3 would also make the run very slow
cfg = ThermalConfig(voxel=4e-3, substrate_thickness=12e-3, substrate_margin=30e-3, final_cooling=600.0, interpass_temperature=473.15 if not mat_name.startswith("Al") else 393.15,
                    monitor_dt=2.0, pool_conductivity_factor=kpool, T_critical=crit.T_critical)
t0 = time.time()
m = ThermalModel(mat, proc, plan.trajectory, plan.step_over, plan.layer_height, cfg).run(verbose=False)
f = m.fields(); rep = assess(f, crit); b = f["born"]; pc = lambda a: float(np.nanmedian(a[b]))
lay = f["layer"]; base = b & (lay < 3); wall = b & (lay >= 3)
part = lambda mask, k: float((np.nan_to_num(rep.risk[k])[mask] > 0.5).mean())
out = dict(material=mat_name, power=power, wall_power=wpower, arc_W=proc.power * power, heat_input_J_mm=proc.power * power / proc.travel_speed / 1e3, build_h=(m.t - 600) / 3600, wait_h=m.t_shift / 3600,
           energy_kwh=m.energy_in / 3.6e6, mass_kg=float(b.sum() * np.prod(f["d"]) * mat.rho), score=rep.score, fraction=rep.fraction,
           base={k: part(base, k) for k in rep.risk}, walls={k: part(wall, k) for k in rep.risk},
           median=dict(peak_over_liquidus=pc(f["peak_temperature"]) / mat.T_liquidus, peak_C=pc(f["peak_temperature"]) - 273.15, time_liquid=pc(f["time_liquid"]),
                       cooling_rate=pc(f["cooling_rate"]), time_critical=pc(f["time_above_critical"])),
           T_critical=float(f["T_critical"]), T_liquidus=mat.T_liquidus, T_boil=mat.T_boil, wall=time.time() - t0)
json.dump(out, open(f"{tag}.json", "w"), indent=1, default=float)
np.savez_compressed(f"{tag}.npz", **{k: v for k, v in f.items()}, **{"risk_" + k: v for k, v in rep.risk.items()})
print(tag, "wall", round(out["wall"]), "score", round(rep.score, 3), {k: round(v, 3) for k, v in rep.fraction.items()}, flush=True)

"""Robot plan, thermal history with snapshots, history maps and defect indicators for one reconstructed part."""
import numpy as np, pickle, time, sys, json
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import assess, criteria_for
from openwaam.solids import VoxelSolid
from openwaam.workflow import plan_build
from openwaam.robot.export import to_rapid
name, mat_name = sys.argv[1], sys.argv[2]
POWER = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
TAG = name if POWER == 1.0 else f"{name}_p{int(round(100 * POWER))}"
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
s = VoxelSolid(np.load(f"rec_{name}.npy"), 1.5e-3, name)
plan = plan_build(s, proc, arm="abb_irb2600" if POWER == 1.0 else None, feature_power=None if POWER == 1.0 else {"solid": POWER, "wall": POWER})
if POWER == 1.0:
    from openwaam.robot import get_arm
    to_rapid(plan.toolpath, f"{name}.mod", module=name.capitalize(), process=proc, traj=plan.trajectory,
             arm=get_arm("abb_irb2600"), part_frame=plan.part_frame)
    pickle.dump(dict(plan=plan, est=None, analysis=s.analysis()), open(f"{name}_plan.pkl", "wb"))
traj = plan.trajectory; crit = criteria_for(mat_name)
x0, y0 = s._xy0(); probes = {}
for lab, fz in (("near the plate", 0.08), ("mid height", 0.5), ("near the top", 0.92)):
    k = int(fz * s.occ.shape[2]); I, J = np.nonzero(s.occ[:, :, k]); i = np.argmin(np.hypot(I - I.mean(), J - J.mean()) * 0 + np.abs(I - np.percentile(I, 75)) + np.abs(J - np.median(J)))
    probes[lab] = (x0 + (I[i] + 0.5) * s.h, y0 + (J[i] + 0.5) * s.h, (k + 0.5) * s.h)
cfg = ThermalConfig(voxel=4e-3, substrate_thickness=12e-3, substrate_margin=30e-3, final_cooling=600.0, interpass_temperature=473.15,
                    monitor_dt=2.0, probes=probes, pool_conductivity_factor=3.0, T_critical=crit.T_critical)
m = ThermalModel(get_material(mat_name), proc, traj, plan.step_over, plan.layer_height, cfg)
ns = m.nsub; born = m.t_act[:, :, ns:] < 1e29
ii = np.nonzero(born.any(axis=(1, 2)))[0]; jj = np.nonzero(born.any(axis=(0, 2)))[0]
i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
S = dict(t=[], tt=[], T=[]); q = lambda T: np.clip((T - 300.0) / 1600.0 * 255.0, 0, 255).astype(np.uint8); t0 = time.time()
while True:
    t_stop = traj.duration + cfg.final_cooling + m.t_shift
    if m.t >= t_stop - 1e-9: break
    m.run(t_end=min(m.t + 15.0, t_stop), verbose=False)
    S["t"].append(m.t); S["tt"].append(m.t - m.t_shift)
    S["T"].append(q(np.where(m.active[i0:i1, j0:j1, ns:] > 0, m.T[i0:i1, j0:j1, ns:], 300.0)))
f = m.fields(); rep = assess(f, crit); sm = m.summary()
crop = lambda a: a[i0:i1, j0:j1] if isinstance(a, np.ndarray) and a.ndim == 3 else a
fc = {k: crop(v) for k, v in f.items()}; fc["x"], fc["y"] = f["x"][i0:i1], f["y"][j0:j1]
np.savez_compressed(f"{TAG}_build.npz", t=np.array(S["t"]), tt=np.array(S["tt"]), T=np.array(S["T"]), origin=m.origin, box=np.array([i0, i1, j0, j1, ns]),
                    hist_t=np.array(m.history["t"]), hist_Tmax=np.array(m.history["Tmax"]), probes=np.array([m.probe_T[k] for k in probes]),
                    probe_names=np.array(list(probes)), **{"risk_" + k: crop(v) for k, v in rep.risk.items()}, **fc)
b = f["born"]; pc = lambda a: float(np.nanmedian(a[b]))
json.dump(dict(material=mat_name, build_time=m.t - cfg.final_cooling, t_end=m.t, wait=m.t_shift, arc_time=traj.arc_time(), energy_in=sm["energy_in"],
               interpass_wait=sm["interpass_wait"], score=rep.score, fraction=rep.fraction, rho=m.mat.rho, plate=[m.nx * m.d[0], m.ny * m.d[1]],
               robot=dict(traj.info), layers=plan.toolpath.n_layers, bead_m=plan.toolpath.weld_length, wire_volume=plan.toolpath.deposited_volume(proc.bead_area),
               median=dict(peak_C=pc(f["peak_temperature"]) - 273.15, time_liquid=pc(f["time_liquid"]), cooling_rate=pc(f["cooling_rate"]),
                           time_critical=pc(f["time_above_critical"])), T_critical=float(f["T_critical"])),
          open(f"{TAG}_build.json", "w"), indent=1, default=float)
print(TAG, "wall", round(time.time() - t0), "build h", round((m.t - 600) / 3600, 2), "score", round(rep.score, 3), {k: round(v, 3) for k, v in rep.fraction.items()}, flush=True)

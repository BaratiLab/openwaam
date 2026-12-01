"""Thermal run for the film: snapshots (optional), history fields, defect indicators."""
import numpy as np, pickle, time, sys, json, dataclasses
from openwaam import get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import assess, criteria_for
name, tag, tuned, snaps = sys.argv[1], sys.argv[2], sys.argv[3] == "tuned", sys.argv[4] == "snap"
P = pickle.load(open("film_plan.pkl", "rb")); plan = P["plan"]; imp = plan.part
traj = plan.trajectory
if tuned:
    traj = dataclasses.replace(traj, power=P["tuned_power"])
crit = criteria_for(name)
def bl(r, z, b=0):
    th = imp.blade_starts()[b][0] + imp.theta(r, z); return (r*np.cos(th), r*np.sin(th), z)
probes = {"back plate rim": (0.090, 0.0, 0.002), "hub core": (0.030, 0.0, 0.020), "blade exit": bl(0.088, 0.012),
          "blade leading edge": bl(0.045, 0.054), "nose": (0.016, 0.0, 0.066), "build plate": (0.115, 0.0, -0.004)}
cfg = ThermalConfig(voxel=3e-3, substrate_thickness=12e-3, substrate_size=(0.26, 0.26), final_cooling=900.0,
                    interpass_temperature=473.15, monitor_dt=2.0, probes=probes, pool_conductivity_factor=3.0, T_critical=crit.T_critical)
m = ThermalModel(get_material(name), plan.process, traj, plan.step_over, plan.layer_height, cfg)
ns = m.nsub
born = m.t_act[:, :, ns:] < 1e29
ii = np.nonzero(born.any(axis=(1, 2)))[0]; jj = np.nonzero(born.any(axis=(0, 2)))[0]
i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
S = dict(t=[], tt=[], T=[])
q = lambda T: np.clip((T - 300.0) / 1600.0 * 255.0, 0, 255).astype(np.uint8)
t0 = time.time()
while True:
    t_stop = traj.duration + cfg.final_cooling + m.t_shift
    if m.t >= t_stop - 1e-9: break
    m.run(t_end=min(m.t + (12.0 if snaps else 600.0), t_stop), verbose=False)
    if snaps:
        S["t"].append(m.t); S["tt"].append(m.t - m.t_shift)
        S["T"].append(q(np.where(m.active[i0:i1, j0:j1, ns:] > 0, m.T[i0:i1, j0:j1, ns:], 300.0)))
f = m.fields(); rep = assess(f, crit); s = m.summary()
crop = lambda a: a[i0:i1, j0:j1] if isinstance(a, np.ndarray) and a.ndim == 3 else a
fc = {k: crop(v) for k, v in f.items()}; fc["x"], fc["y"] = f["x"][i0:i1], f["y"][j0:j1]
np.savez_compressed(f"{tag}.npz", t=np.array(S["t"]), tt=np.array(S["tt"]), T=np.array(S["T"]), origin=m.origin, box=np.array([i0, i1, j0, j1, ns]),
                    hist_t=np.array(m.history["t"]), probes=np.array([m.probe_T[k] for k in probes]), probe_names=np.array(list(probes)),
                    **{"risk_" + k: crop(v) for k, v in rep.risk.items()}, **fc)
json.dump(dict(material=name, tuned=tuned, build_time=m.t - cfg.final_cooling, t_end=m.t, wait=m.t_shift, arc_time=traj.arc_time(),
               energy_in=s["energy_in"], interpass_wait=s["interpass_wait"], interpass_temperature=s["interpass_temperature"],
               score=rep.score, fraction=rep.fraction, rho=m.mat.rho, wall=time.time() - t0), open(f"{tag}.json", "w"), indent=1, default=float)
print(tag, "wall", round(time.time() - t0), "score", round(rep.score, 4), {k: round(v, 4) for k, v in rep.fraction.items()})

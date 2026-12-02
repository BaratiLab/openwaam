"""Bracket build with temperature snapshots, for the film."""
import numpy as np, pickle, time, sys, json, dataclasses
from model import bracket
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import assess, criteria_for
from openwaam.workflow import plan_build
name = "Ti-6Al-4V"
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
s = bracket(); s.save_stl("impeller.stl")
plan = plan_build(s, proc, arm="abb_irb2600")
tuned = plan_build(s, proc, arm=None, feature_power={"solid": 0.8, "wall": 0.7})
pickle.dump(dict(plan=plan, est=None, tuned_power=tuned.trajectory.power, analysis=s.analysis()), open("film_plan.pkl", "wb"))
traj = plan.trajectory; crit = criteria_for(name)
probes = {"front rail, top": (0.0, -0.050, 0.098), "back rail, top": (0.0, 0.050, 0.106), "web": (0.0, -0.050, 0.050),
          "base rail": (0.080, -0.050, 0.010), "boss": (0.130, 0.0, 0.012), "build plate": (0.0, 0.0, -0.004)}
cfg = ThermalConfig(voxel=4e-3, substrate_thickness=12e-3, substrate_margin=30e-3, final_cooling=600.0, interpass_temperature=473.15,
                    monitor_dt=2.0, probes=probes, pool_conductivity_factor=3.0, T_critical=crit.T_critical)
m = ThermalModel(get_material(name), proc, traj, plan.step_over, plan.layer_height, cfg)
ns = m.nsub; born = m.t_act[:, :, ns:] < 1e29
ii = np.nonzero(born.any(axis=(1, 2)))[0]; jj = np.nonzero(born.any(axis=(0, 2)))[0]
i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
print("grid", m.T.shape, "plate m", m.nx * m.d[0], m.ny * m.d[1], flush=True)
S = dict(t=[], tt=[], T=[]); q = lambda T: np.clip((T - 300.0) / 1600.0 * 255.0, 0, 255).astype(np.uint8); t0 = time.time()
while True:
    t_stop = traj.duration + cfg.final_cooling + m.t_shift
    if m.t >= t_stop - 1e-9: break
    m.run(t_end=min(m.t + 12.0, t_stop), verbose=False)
    S["t"].append(m.t); S["tt"].append(m.t - m.t_shift)
    S["T"].append(q(np.where(m.active[i0:i1, j0:j1, ns:] > 0, m.T[i0:i1, j0:j1, ns:], 300.0)))
f = m.fields(); rep = assess(f, crit); sm = m.summary()
crop = lambda a: a[i0:i1, j0:j1] if isinstance(a, np.ndarray) and a.ndim == 3 else a
fc = {k: crop(v) for k, v in f.items()}; fc["x"], fc["y"] = f["x"][i0:i1], f["y"][j0:j1]
np.savez_compressed("build.npz", t=np.array(S["t"]), tt=np.array(S["tt"]), T=np.array(S["T"]), origin=m.origin, box=np.array([i0, i1, j0, j1, ns]),
                    hist_t=np.array(m.history["t"]), probes=np.array([m.probe_T[k] for k in probes]), probe_names=np.array(list(probes)),
                    **{"risk_" + k: crop(v) for k, v in rep.risk.items()}, **fc)
json.dump(dict(material=name, build_time=m.t - cfg.final_cooling, t_end=m.t, wait=m.t_shift, arc_time=traj.arc_time(), energy_in=sm["energy_in"],
               interpass_wait=sm["interpass_wait"], score=rep.score, fraction=rep.fraction, rho=m.mat.rho, plate=[m.nx * m.d[0], m.ny * m.d[1]]),
          open("build.json", "w"), indent=1, default=float)
print("done wall", round(time.time() - t0), "score", round(rep.score, 3), flush=True)

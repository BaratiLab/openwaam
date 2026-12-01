"""Part-scale thermal history of the impeller build with interpass control."""
import numpy as np, pickle, time, sys, json
from openwaam import get_material
from openwaam.partscale import ThermalConfig, ThermalModel

P = pickle.load(open("plan.pkl", "rb"))
traj, lh, so, imp, proc = P["traj"], P["lh"], P["so"], P["imp"], P["proc"]
mat = get_material("Ti-6Al-4V")
import dataclasses
K_POOL = 3.0      # effective liquid conductivity: stands in for convection in the pool, which this model does not resolve
mat = dataclasses.replace(mat, k_liquid=mat.k_liquid * K_POOL)
LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 473.15
VOX = float(sys.argv[2]) if len(sys.argv) > 2 else 3e-3
bench = len(sys.argv) > 3
def bl(r, z, b=0):
    th = imp.blade_starts()[b][0] + imp.theta(r, z)
    return (r*np.cos(th), r*np.sin(th), z)
probes = {"back plate rim": (0.090, 0.0, 0.002), "hub core": (0.030, 0.0, 0.020),
          "blade exit": bl(0.088, 0.012), "blade leading edge": bl(0.045, 0.054), "nose": (0.016, 0.0, 0.066),
          "build plate": (0.115, 0.0, -0.004)}
cfg = ThermalConfig(voxel=VOX, substrate_thickness=12e-3, substrate_size=(0.26, 0.26), final_cooling=900.0,
                    interpass_temperature=LIMIT, interpass_max_wait=3600.0, monitor_dt=2.0, probes=probes)
m = ThermalModel(mat, proc, traj, so, lh, cfg)
print("grid", m.T.shape, "dt", m.dt, "traj h", traj.duration/3600, flush=True)
if bench:
    t0 = time.time(); m.run(t_end=20.0, verbose=False); print("s per sim-s", (time.time()-t0)/20); sys.exit()
ns = m.nsub
ii = np.nonzero((m.t_act[:, :, ns:] < 1e29).any(axis=(1, 2)))[0]; jj = np.nonzero((m.t_act[:, :, ns:] < 1e29).any(axis=(0, 2)))[0]
i0, i1, j0, j1 = ii[0], ii[-1]+1, jj[0], jj[-1]+1
S = dict(t=[], tt=[], T=[], plate=[], layer=[])
q = lambda T: np.clip((T - 300.0) / (1900.0 - 300.0) * 255.0, 0, 255).astype(np.uint8)
DT_SNAP = 12.0
nxt = [0.0]; t0 = time.time()
def dump(final=False):
    np.savez_compressed("thermal_tmp.npz", t=np.array(S["t"]), tt=np.array(S["tt"]), T=np.array(S["T"]), plate=np.array(S["plate"]),
                        t_act=m.t_act[i0:i1, j0:j1, ns:], origin=m.origin, d=m.d, box=np.array([i0, i1, j0, j1, ns]),
                        hist_t=np.array(m.history["t"]), hist_Tmax=np.array(m.history["Tmax"]),
                        probes=np.array([m.probe_T[k] for k in probes]), probe_names=np.array(list(probes)),
                        probe_xyz=np.array([probes[k] for k in probes]), Tpeak=m.Tpeak[i0:i1, j0:j1, ns:], t_cool=m.t_cool[i0:i1, j0:j1, ns:],
                        layer_of=m.layer_of[i0:i1, j0:j1, ns:], shape=np.array(m.T.shape))
    import os; os.replace("thermal_tmp.npz", "thermal.npz")
while True:
    t_stop = traj.duration + cfg.final_cooling + m.t_shift
    if m.t >= t_stop - 1e-9: break
    m.run(t_end=min(m.t + DT_SNAP, t_stop), verbose=False)
    S["t"].append(m.t); S["tt"].append(m.t - m.t_shift)
    S["T"].append(q(np.where(m.active[i0:i1, j0:j1, ns:] > 0, m.T[i0:i1, j0:j1, ns:], 300.0)))
    S["plate"].append(q(m.T[:, :, ns-1]))
    if len(S["t"]) % 100 == 0:
        k = max(m.interpass) if m.interpass else -1
        print(f"t={m.t/3600:5.2f} h traj={100*(m.t-m.t_shift)/traj.duration:5.1f}% layer {k} interpass {m.interpass.get(k,0):.0f} K wait {m.waits.get(k,0):.0f} s "
              f"Tmax {m.history['Tmax'][-1]:.0f} wall {time.time()-t0:.0f} s", flush=True)
    if len(S["t"]) % 400 == 0: dump()
dump()
s = m.summary(); json.dump(s, open("thermal_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in s.items() if k not in ("interpass_temperature", "interpass_wait")}, default=float))
print("interpass", {k: round(v) for k, v in s["interpass_temperature"].items()})
print("waits", {k: round(v) for k, v in s["interpass_wait"].items()})

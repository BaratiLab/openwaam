"""Rib build in one alloy at the starting settings, with temperature snapshots for the film."""
import numpy as np, sys, json, time
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.defects import criteria_for
from openwaam.solids import VoxelSolid
from openwaam.workflow import plan_build
mat_name = sys.argv[1]
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
s = VoxelSolid(np.load("rec_rib.npy"), 1.5e-3, "rib")
plan = plan_build(s, proc, arm=None)
mat = get_material(mat_name); crit = criteria_for(mat_name); al = mat_name.startswith("Al")
cfg = ThermalConfig(voxel=4e-3, substrate_thickness=12e-3, substrate_margin=30e-3, final_cooling=300.0, interpass_temperature=393.15 if al else 473.15,
                    monitor_dt=2.0, pool_conductivity_factor=1.0 if al else 3.0, T_critical=crit.T_critical)
traj = plan.trajectory
m = ThermalModel(mat, proc, traj, plan.step_over, plan.layer_height, cfg)
ns = m.nsub; born = m.t_act[:, :, ns:] < 1e29
ii = np.nonzero(born.any(axis=(1, 2)))[0]; jj = np.nonzero(born.any(axis=(0, 2)))[0]
i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
S = dict(t=[], tt=[], T=[], Tmax=[]); t0 = time.time()
q = lambda T: np.clip(T / mat.T_liquidus / 1.5 * 255.0, 0, 255).astype(np.uint8)          # stored as T / T_liquidus, 0 .. 1.5
while True:
    t_stop = traj.duration + cfg.final_cooling + m.t_shift
    if m.t >= t_stop - 1e-9: break
    m.run(t_end=min(m.t + 10.0, t_stop), verbose=False)
    S["t"].append(m.t); S["tt"].append(m.t - m.t_shift)
    a = m.active[i0:i1, j0:j1, ns:] > 0; T = m.T[i0:i1, j0:j1, ns:]
    S["T"].append(q(np.where(a, T, 0.0))); S["Tmax"].append(float(T[a].max()) if a.any() else 300.0)
f = m.fields()
np.savez_compressed(f"snap_{mat_name}.npz", t=np.array(S["t"]), tt=np.array(S["tt"]), T=np.array(S["T"]), Tmax=np.array(S["Tmax"]),
                    t_act=m.t_act[i0:i1, j0:j1, ns:], x=f["x"][i0:i1], y=f["y"][j0:j1], z=f["z"], d=f["d"], T_liquidus=mat.T_liquidus,
                    duration=traj.duration, traj_t=traj.t, traj_pos=traj.pos, traj_arc=traj.arc, traj_layer=traj.layer)
print(mat_name, "wall", round(time.time() - t0), flush=True)

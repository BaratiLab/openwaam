"""Part-scale thermal model of the Ding / NAFEMS four-layer wall (a 150 mm length of it): peak temperature in the plate."""
import numpy as np, time, sys
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory
k = float(sys.argv[1]) if len(sys.argv) > 1 else None
mat = get_material("ER70S-6").with_(emissivity=0.2)
if k: mat = mat.with_(k_solid=k)
proc = Process(current=124.77, voltage=20.0, efficiency=0.9, wire_feed_speed=10 / 60, wire_diameter=0.0008, travel_speed=0.00833)
bead = BeadModel(width=0.005, height=0.003)
LEN = 0.150
tp = Toolpath.wall(LEN, 4, 0.002, proc.travel_speed, bead, alternate=False, interpass_dwell=400.0)
tr = plan_tcp_trajectory(tp, ds=1e-3)
cfg = ThermalConfig(voxel=1e-3, voxel_z=1e-3, substrate_thickness=0.012, substrate_size=(LEN, 0.060), T_ambient=297.0, T_substrate=297.0,
                    h_conv=5.7, h_base=300.0, pool_conductivity_factor=3.0, final_cooling=60.0)
m = ThermalModel(mat, proc, tr, 0.005, 0.002, cfg)
t = time.time(); m.run(verbose=False); print("wall-clock", round(time.time() - t), "s; power", proc.power if hasattr(proc, "power") else None, m.summary().get("peak_temperature"))
ns = m.nsub; ix = m.Tpeak.shape[0] // 2
np.savez(f"ding_tpeak{'' if not k else '_k%g' % k}.npz", Tpeak=m.Tpeak[ix], y=m.centres(1), z=m.centres(2), nsub=ns, interpass=np.array(list(m.interpass.values())))
P = m.Tpeak[ix, :, :ns]; y = m.centres(1)
for thr in (297 + 150, 297 + 300, 297 + 500, 1750):
    msk = P > thr; print("Tpeak >", thr, "K: half-width at top", 1e3 * np.abs(y[msk[:, -1]]).max() if msk[:, -1].any() else 0, "mm, depth", int(msk.any(axis=0).sum()), "mm")
print("interpass", m.interpass)

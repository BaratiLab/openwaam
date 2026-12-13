"""First-layer plate peaks (K), with and without the exposed-face model."""
import json
import numpy as np
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory

proc = Process(current=124.77, voltage=20., efficiency=.9, wire_feed_speed=10/60,
               wire_diameter=.0008, travel_speed=.00833)
tp = Toolpath.wall(.15, 4, .002, proc.travel_speed, BeadModel(.005,.003),
                   alternate=False, interpass_dwell=400.)
traj = plan_tcp_trajectory(tp, ds=.001)
for on in (False, True):
    cfg = ThermalConfig(voxel=.001, voxel_z=.001, substrate_thickness=.012,
                        substrate_size=(.15,.06), T_ambient=297., T_substrate=297.,
                        h_conv=5.7, h_base=300., pool_conductivity_factor=3., evaporation=on)
    m = ThermalModel(get_material("ER70S-6").with_(emissivity=.2), proc, traj, .005, .002, cfg)
    m.run(t_end=60.,verbose=False)
    peak = m.Tpeak[m.nx//2,:,:m.nsub]
    vals = [float(np.interp(y, m.centres(1), peak[:,k])) - 273.15
            for y,k in ((.005,-1),(.020,-1),(0,0),(0,4))]
    print(json.dumps(dict(evaporation=on, peak_C=vals,
                          max_error_K=max(abs(np.array(vals)-[364,103,192,222])))),flush=True)

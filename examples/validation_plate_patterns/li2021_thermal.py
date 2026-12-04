"""Thermal model of the deposition-pattern experiment of Li, Lin, Xia, Zhang and Fu,
Metals 11 (2021) 485: an 80 mm square of H13, three layers, on a 150 x 150 x 8 mm Q345
plate held at one edge. Four patterns: raster in sequence, raster alternating from both
sides, square rings from the inside out, and from the outside in.
Writes the peak temperature of the plate, which the distortion model turns into plastic strain.
usage: li2021_thermal.py <case 1-4> <out.npz>
"""
import sys, time
import numpy as np
from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory

PITCH, SIDE, LAYERS = 5.75e-3, 80.5e-3, 3            # distance per pass (Table 3); 14 passes; 3 layers
PROC = Process(current=144.0, voltage=19.0, efficiency=0.8, wire_feed_speed=5.0 / 60, wire_diameter=1.2e-3, travel_speed=0.2 / 60)
HEIGHT = np.pi / 4 * PROC.wire_diameter ** 2 * PROC.wire_feed_speed / PROC.travel_speed / PITCH      # 4.9 mm per layer
# the paper's time axis: about 1700 s per raster layer and 2200 s per ring layer, of which 300 s is the dwell
PAUSE = {1: 76.0, 2: 76.0, 3: 223.0, 4: 223.0}


def passes(case):
    """List of polylines (in-plane, m) of one layer; origin at the centre of the square, +y towards the free end."""
    rows = [-SIDE / 2 + PITCH * (j + 0.5) for j in range(14)]
    if case in (1, 2):
        order = list(range(14)) if case == 1 else [v for pair in zip(range(13, 6, -1), range(0, 7)) for v in pair]
        out = []
        for n, j in enumerate(order):
            x = (-SIDE / 2, SIDE / 2) if n % 2 == 0 else (SIDE / 2, -SIDE / 2)
            out.append([(x[0], rows[j]), (x[1], rows[j])])
        return out
    rings = []
    for k in range(7):
        r = PITCH * (k + 0.5)
        rings.append([(-r, -r), (r, -r), (r, r), (-r, r), (-r, -r)])
    return rings if case == 3 else rings[::-1]


def toolpath(case):
    tp = Toolpath(bead_width=PITCH, layer_height=HEIGHT, travel_speed=PROC.travel_speed)
    for L in range(LAYERS):
        z = HEIGHT * (L + 1)
        for pts in passes(case):
            tp.travel_to((pts[0][0], pts[0][1], z), layer=L)
            tp.weld([(x, y, z) for x, y in pts], layer=L)
            tp.dwell(PAUSE[case], layer=L)
        tp.dwell(300.0, layer=L)
    return tp


if __name__ == "__main__":
    case = int(sys.argv[1])
    tr = plan_tcp_trajectory(toolpath(case), ds=2.5e-3)
    mat = get_material("ER70S-6")
    cfg = ThermalConfig(voxel=2.5e-3, voxel_z=HEIGHT / 3, substrate_thickness=8e-3, substrate_size=(0.150, 0.150),
                        T_ambient=298.0, T_substrate=298.0, h_conv=10.0, h_base=10.0, pool_conductivity_factor=2.0, final_cooling=600.0)
    m = ThermalModel(mat, PROC, tr, PITCH, HEIGHT, cfg)
    t0 = time.time(); m.run(verbose=False)
    ns = m.nsub
    np.savez(sys.argv[2], Tpeak=m.Tpeak[:, :, :ns], x=m.centres(0), y=m.centres(1), z=m.centres(2)[:ns], T_end=m.T[:, :, :ns],
             duration=tr.duration, height=HEIGHT, active=m.t_act < 1e29, nsub=ns, d=m.d)
    P = m.Tpeak[:, :, :ns]
    print(f"case {case}: build {tr.duration:.0f} s, wall-clock {time.time()-t0:.0f} s, grid {m.Tpeak.shape}, layer {HEIGHT*1e3:.2f} mm; "
          f"plate peak: top max {P[:, :, -1].max()-273:.0f} C, underside centre {P[P.shape[0]//2, P.shape[1]//2, 0]-273:.0f} C, "
          f"underside max {P[:, :, 0].max()-273:.0f} C", flush=True)

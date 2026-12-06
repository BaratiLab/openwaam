import numpy as np

from openwaam import Process, get_material
from openwaam.defects import DefectCriteria, assess, criteria_for
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory
from openwaam.tune import coordinate_search
from openwaam.vision import count_blades, find_parts


def _wall(power=None, layers=3):
    mat, proc = get_material("ER70S-6"), Process()
    bead = BeadModel.from_process(proc)
    lh = bead.layer_height_wall()
    tp = Toolpath(bead_width=bead.width, layer_height=lh, travel_speed=proc.travel_speed)
    for k in range(layers):
        tp.weld([np.array([0, 0, (k + 1) * lh]), np.array([0.03, 0, (k + 1) * lh])], layer=k, power=power or 1.0)
        tp.dwell(3.0, layer=k)
    traj = plan_tcp_trajectory(tp.retract())
    cfg = ThermalConfig(voxel=1.5e-3, substrate_thickness=4e-3, substrate_margin=6e-3, final_cooling=20.0)
    return mat, ThermalModel(mat, proc, traj, bead.width, lh, cfg).run(verbose=False)


def test_history_maps_of_a_wall_make_physical_sense():
    mat, m = _wall()
    f = m.fields()
    born = f["born"]
    assert born.any() and (f["time_liquid"][born] > 0).mean() > 0.5 and f["time_liquid"][born].max() < 30
    lay = f["layer"]
    top = born[:, :, :-1] & born[:, :, 1:] & (lay[:, :, 1:] > lay[:, :, :-1])     # top voxels of a layer that was welded onto
    centre = np.zeros_like(top); centre[:, top.shape[1] // 2, :] = True
    assert np.median(f["reheat_peak"][:, :, :-1][top & centre]) >= mat.T_solidus  # the next bead remelts what it lands on
    assert np.median(f["reheat_peak"][born]) < f["peak_temperature"][born].max()
    rate = f["cooling_rate"][born]
    assert np.isfinite(rate).mean() > 0.95 and 10 < np.nanmedian(rate) < 5000
    rep = assess(f, criteria_for(mat.name))
    assert set(rep.fraction) == set(rep.risk) and 0 <= rep.score <= 5
    assert rep.fraction["lack_of_fusion"] < 0.2


def test_arc_power_multiplier_scales_the_energy():
    _, full = _wall()
    _, low = _wall(power=0.6)
    assert np.isclose(low.energy_in / full.energy_in, 0.6, rtol=0.02)
    assert np.nanmean(low.fields()["peak_temperature"]) < np.nanmean(full.fields()["peak_temperature"])


def test_lack_of_fusion_needs_a_later_neighbour_and_a_cold_interface():
    born = np.ones((3, 3, 2), dtype=bool)                             # only the middle column is interior
    t_act = np.zeros((3, 3, 2)); t_act[:, :, 1] = 100.0              # second layer arrives much later
    Ts = 1500.0
    re = np.full((3, 3, 2), 1600.0); re[1, 1, 0] = 1000.0            # one voxel under the new layer never got hot
    f = dict(born=born, t_act=t_act, reheat_peak=re, peak_temperature=np.full(born.shape, 1700.0),
             time_liquid=np.ones(born.shape), time_above_critical=np.zeros(born.shape),
             cooling_rate=np.full(born.shape, 300.0), T_solidus=Ts, T_boil=3000.0)
    r = assess(f, DefectCriteria(fusion_at="centre"))                  # reheat judged at the voxel centre
    assert r.risk["lack_of_fusion"][1, 1, 0] == 1.0 and np.nansum(r.risk["lack_of_fusion"]) == 1.0
    assert np.isclose(r.fraction["lack_of_fusion"], 1 / 18) and r.fraction["vaporisation"] == 0.0
    r = assess(f, DefectCriteria())                                    # at the face: (1000 + 1700) / 2 = 1350 K
    assert np.isclose(r.risk["lack_of_fusion"][1, 1, 0], (1500 - 1350) / 1500 / 0.15)
    assert np.isclose(r.fraction["lack_of_fusion"], 1 / 18)


def test_blade_count_from_a_synthetic_wheel():
    n, size = 13, 400
    y, x = np.mgrid[:size, :size] - size / 2
    r, th = np.hypot(x, y), np.arctan2(y, x)
    img = np.full((size, size), 255.0)
    disc = r < 170
    img[disc] = 150 + 60 * np.sign(np.sin(n * (th + 0.004 * r)))[disc]       # swept blades
    parts = find_parts(img)
    assert len(parts) == 1
    box, mask = parts[0]
    count, conf, tilt = count_blades(img[box[0]:box[1], box[2]:box[3]], mask)
    assert count == n and conf > 0.5 and tilt < 10


def test_coordinate_search_finds_the_minimum_and_caches():
    calls = []
    def f(s):
        calls.append(dict(s))
        return (s["a"] - 2) ** 2 + (s["b"] + 1) ** 2, {}
    best, log = coordinate_search(f, dict(a=[0, 1, 2, 3], b=[-2, -1, 0]), dict(a=0, b=0), rounds=2, verbose=False)
    assert best == dict(a=2, b=-1) and len(calls) == len(log) and len(log) < 4 * 3 + 1

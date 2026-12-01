import numpy as np

from openwaam import Process, get_material
from openwaam.parts import Impeller
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory


def test_impeller_layers_fill_the_hub_and_stay_inside():
    imp = Impeller()
    lh, step = 2e-3, 5.6e-3
    layers = imp.layers(lh, step)
    assert len(layers) == round(imp.height / lh)
    for k, loops in enumerate(layers):
        z = (k + 0.5) * lh
        rings = sorted(float(np.hypot(*l[0])) for l in loops if np.allclose(l[0], l[-1], atol=1e-9))
        assert rings, "every layer has hub rings"
        assert max(np.diff(rings), default=0.0) <= step * (1 + 1e-6)          # no gap between rings
        assert rings[-1] <= imp.r_hub(z) and rings[0] >= imp.r_bore
        for l in loops:
            assert np.hypot(l[:, 0], l[:, 1]).max() <= imp.radius + 1e-9
    n_open = [sum(not np.allclose(l[0], l[-1], atol=1e-9) for l in loops) for loops in layers]
    assert max(n_open) == imp.n_blades + imp.n_splitters and n_open[0] == 0 and n_open[-1] == 0


def test_impeller_mesh_matches_the_parameters():
    imp = Impeller()
    tris = imp.mesh(n_theta=48, n_z=20, n_r=20, n_h=6)
    pts = tris.reshape(-1, 3)
    assert np.isclose(pts[:, 2].max(), imp.height) and np.isclose(pts[:, 2].min(), 0.0)
    assert abs(np.hypot(pts[:, 0], pts[:, 1]).max() - imp.radius) < 0.006
    v = imp.volume()
    assert 0 < v["blades"] < v["hub"]
    assert np.isclose(np.degrees(imp.max_overhang()), 21.8, atol=0.1)


def test_interpass_control_waits_until_the_start_point_has_cooled():
    mat, proc = get_material("ER70S-6"), Process()
    bead = BeadModel.from_process(proc)
    lh = bead.layer_height_wall()
    traj = plan_tcp_trajectory(Toolpath.wall(0.03, 3, lh, proc.travel_speed, bead, alternate=False))
    limit = 450.0
    base = dict(voxel=1.5e-3, substrate_thickness=4e-3, substrate_margin=6e-3, final_cooling=1.0)
    free = ThermalModel(mat, proc, traj, bead.width, lh, ThermalConfig(**base)).run(verbose=False)
    held = ThermalModel(mat, proc, traj, bead.width, lh,
                        ThermalConfig(interpass_temperature=limit, **base)).run(verbose=False)
    assert free.interpass[1] > limit + 50                       # without control the wall starts hot
    assert all(held.interpass[k] <= limit + 1.0 for k in (1, 2))
    assert held.waits[1] > 1.0 and np.isclose(held.t_shift, sum(held.waits.values()))
    assert np.isclose(held.t, free.t + held.t_shift, atol=2 * held.dt)
    part = held.active.astype(bool); part[:, :, : held.nsub] = False
    assert part.sum() == (free.active.astype(bool).sum() - free.nsub * free.nx * free.ny)   # same metal either way

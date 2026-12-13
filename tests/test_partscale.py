import numpy as np
import pytest

from openwaam import Process, get_material
from openwaam.partscale import InherentStrainModel, ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory

STEEL = get_material("ER70S-6")


def test_rosenthal_thick_plate():
    """Moving point source on a thick plate (Rosenthal 1946)."""
    mat = STEEL.with_(cp_liquid=650.0, k_liquid=30.0, latent_fusion=0.0, emissivity=0.0)
    P, v = 1000.0, 5e-3
    proc = Process(current=100, voltage=10, efficiency=1.0, travel_speed=v)
    tp = Toolpath(travel_speed=v)
    tp.weld([[0, 0, 0], [0.05, 0, 0]])
    tr = plan_tcp_trajectory(tp, ds=1e-3, accel=100)
    cfg = ThermalConfig(voxel=1e-3, voxel_z=1e-3, substrate_thickness=18e-3, substrate_margin=22e-3,
                        deposit=False, evaporation=False, h_conv=0, h_base=0, goldak_a=1.5e-3, goldak_b=1.5e-3,
                        goldak_cf=1.5e-3, goldak_cr=1.5e-3, goldak_ff=1.0, final_cooling=0)
    m = ThermalModel(mat, proc, tr, 6e-3, 2e-3, cfg)
    m.run(t_end=tr.t[-1] - 0.2, verbose=False)
    k = 30.0
    a = k / (mat.rho * mat.cp_solid)
    xt = tr.position(m.t)[0]
    X, Y, Z = np.meshgrid(m.centres(0), m.centres(1), m.centres(2), indexing="ij")
    xi = X - xt
    R = np.sqrt(xi ** 2 + Y ** 2 + Z ** 2)
    exact = 300 + P / (2 * np.pi * k * R) * np.exp(-v * (xi + R) / (2 * a))
    sel = (R > 5e-3) & (R < 15e-3) & (Z > -10e-3)
    err = np.abs(m.T - exact)[sel] / (exact[sel] - 300 + 50)
    assert err.mean() < 0.01
    assert err.max() < 0.08
    assert m.stored_energy() == pytest.approx(m.energy_in, rel=1e-6)   # adiabatic: nothing lost


def test_energy_balance_with_deposition():
    proc = Process()
    bead = BeadModel.from_process(proc)
    tp = Toolpath.wall(0.03, 2, bead.layer_height_wall(), proc.travel_speed, bead, interpass_dwell=2.0)
    tr = plan_tcp_trajectory(tp, ds=2e-3)
    cfg = ThermalConfig(voxel=1.5e-3, substrate_thickness=6e-3, substrate_margin=8e-3, final_cooling=2.0)
    m = ThermalModel(STEEL, proc, tr, bead.width, tp.layer_height, cfg)
    m.run(verbose=False)
    s = m.summary()
    assert s["peak_temperature"] > STEEL.T_liquidus
    assert s["deposited_volume"] > 0
    # arc energy in = stored + lost, less the enthalpy still owed for the last voxels born
    assert m.energy_in == pytest.approx(m.stored_energy() + m.energy_lost - m._debt, rel=1e-6)
    assert m._debt < 0.02 * m.energy_in
    assert 1 in m.interpass and m.interpass[1] > cfg.T_ambient


def test_patch_uniform_shrinkage_is_stress_free():
    act = np.ones((4, 3, 3), bool)
    grp = np.zeros(act.shape, int)
    fem = InherentStrainModel(STEEL, act, grp, (2e-3, 2e-3, 1e-3), inherent_strain=(-1e-3,) * 3)
    r = fem.run(clamp="corners")
    assert r.von_mises(r.stress).max() < 1.0            # Pa
    assert np.abs(r.u).max() == pytest.approx(8e-6, rel=1e-6)


@pytest.mark.parametrize("ne,n1,n2", [(50, 1, 2), (50, 2, 4)])
def test_bimetal_strip_curvature(ne, n1, n2):
    """Layer with shrinkage e on a strip: curvature 6 e h1 h2 / (h1 + h2)^3."""
    L, h1, h2, e = 0.1, 2e-3, 4e-3, -1e-3
    act = np.ones((ne, 1, n1 + n2), bool)
    grp = -np.ones(act.shape, int)
    grp[:, :, n2:] = 0
    fem = InherentStrainModel(STEEL.with_(poisson=0.0), act, grp, (L / ne, 2e-3, h1 / n1),
                              inherent_strain=(e, 0, 0))
    r = fem.run(clamp="bottom")
    x = np.arange(ne + 1) * L / ne
    c = (x > 0.25 * L) & (x < 0.75 * L)
    kap = 2 * np.polyfit(x[c], r.u[:, 0, 0, 2][c], 2)[0]
    assert abs(kap) == pytest.approx(abs(6 * e * h1 * h2 / (h1 + h2) ** 3), rel=0.01)
    # while clamped the layer carries E * e
    assert r.von_mises(r.stress_clamped).max() == pytest.approx(STEEL.youngs * abs(e), rel=0.01)


def _wall_on_plate(**kw):
    act = np.ones((20, 9, 8), bool)
    grp = -np.ones(act.shape, int)
    act[:, :, 4:] = False
    act[:, 4, 4:] = True
    grp[:, 4, 4:] = np.arange(4)[None, :]
    return InherentStrainModel(STEEL, act, grp, (5e-3, 2.5e-3, 2e-3), **kw)


def test_yield_cap_limits_the_stress_of_a_thermal_shrinkage():
    e = InherentStrainModel.thermal_shrinkage(STEEL)
    assert e[0] < -5 * STEEL.yield_stress / STEEL.youngs            # far beyond the yield strain
    free = _wall_on_plate(inherent_strain=(e[0], 0, 0)).run()
    capped = _wall_on_plate(inherent_strain=(e[0], 0, 0), yield_cap=True).run()
    assert free.von_mises(free.stress_clamped).max() > 3 * STEEL.yield_stress
    assert capped.von_mises(capped.stress_clamped).max() < 1.02 * STEEL.yield_stress


def test_plate_zone_adds_to_the_bow():
    def bow(r):
        w = r.u[:, 0, 0, 2]
        return w.max() - w.min()
    e = InherentStrainModel.thermal_shrinkage(STEEL)
    T_peak = np.full((20, 9, 8), 300.0)
    T_peak[:, 3:6, 3] = 900.0                                        # hot strip of plate under the bead
    sub = InherentStrainModel.plastic_strain_from_peak_temperature(T_peak, STEEL)
    assert sub[0, 0, 0, 0] == 0.0 and sub[0, 4, 3, 0] < 0.0
    sub[..., 1:] = 0.0
    a = _wall_on_plate(inherent_strain=(e[0], 0, 0), yield_cap=True).run()
    b = _wall_on_plate(inherent_strain=(e[0], 0, 0), yield_cap=True, substrate_strain=sub).run()
    assert bow(b) > 1.1 * bow(a)


# ---- strain along the bead for beads in any direction; clamps other than the underside
def _strip_model(axis, **kw):
    """A plate with one bead across it along x (axis 0) or y (axis 1), shrinking along its length."""
    from openwaam.partscale import InherentStrainModel
    mat = get_material("ER70S-6")
    n = (12, 6, 3) if axis == 0 else (6, 12, 3)
    act = np.zeros(n, bool); grp = -np.ones(n, int)
    act[:, :, :2] = True
    sl = (slice(None), slice(2, 4), 2) if axis == 0 else (slice(2, 4), slice(None), 2)
    act[sl] = True; grp[sl] = 0
    d = np.zeros(3); d[axis] = 1.0
    field = InherentStrainModel.along_direction(-2e-3, np.broadcast_to(d, n + (3,)))
    return InherentStrainModel(mat, act, grp, (2e-3, 2e-3, 2e-3), inherent_strain=field, **kw), act


def test_strain_along_direction_is_the_dyad_of_the_direction():
    from openwaam.partscale import InherentStrainModel
    e = InherentStrainModel.along_direction(-1e-3, np.array([[1.0, 0, 0], [0, 1.0, 0], [np.sqrt(0.5), np.sqrt(0.5), 0]]))
    assert np.allclose(e[0], [-1e-3, 0, 0, 0, 0, 0]) and np.allclose(e[1], [0, -1e-3, 0, 0, 0, 0])
    assert np.allclose(e[2], [-5e-4, -5e-4, 0, -1e-3, 0, 0])            # engineering shear xy = 2 e dx dy


def test_a_bead_along_y_distorts_like_the_same_bead_along_x_turned():
    rx = _strip_model(0)[0].run(); ry = _strip_model(1)[0].run()
    assert np.allclose(rx.u[..., 2], np.swapaxes(ry.u[..., 2], 0, 1), atol=1e-9)
    assert np.allclose(rx.u[..., 0], np.swapaxes(ry.u[..., 1], 0, 1), atol=1e-9)
    assert np.abs(rx.u[..., 2]).max() > 1e-6


def test_clamp_can_be_a_set_of_nodes_and_can_stay_on():
    fem, act = _strip_model(0)
    nodes = np.zeros(tuple(s + 1 for s in act.shape), bool)
    nodes[0, :, :] = True                                               # held along the edge x = 0, like a cantilever
    r = fem.run(clamp=nodes, release=False)
    assert np.allclose(r.u[0], 0.0) and np.array_equal(r.u, r.u_clamped)
    assert abs(r.u[-1, :, 0, 2]).max() > 5 * abs(r.u[1, :, 0, 2]).max()      # the free end moves most

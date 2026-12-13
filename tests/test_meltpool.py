"""Verification of the melt-pool solver against analytic results."""
import numpy as np
import pytest
from scipy.special import erf

from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim
from openwaam.meltpool import kernels as K

STEEL = get_material("ER70S-6")


def test_enthalpy_inversion_roundtrip():
    m = STEEL.thermal_array()
    for a in (0.0, 0.3, 1.0):
        for T in (300.0, 1749.0, 1760.0, 1799.9, 1800.0, 2500.0):
            E = K.mix_energy(a, T, m, 5.0, 520.0)
            assert K.mix_temperature(E, a, m, 5.0, 520.0) == pytest.approx(T, rel=1e-10)
    # python-side enthalpy agrees with the kernel
    for T in (300.0, 1775.0, 2400.0):
        assert float(STEEL.enthalpy(T)) == pytest.approx(K.h_metal(T, m), rel=1e-12)


def _quiet_cfg(**kw):
    base = dict(transfer="none", arc_pressure=False, lorentz=False, marangoni=False,
                evaporation=False, gravity=0.0, h_conv=0.0, far_field_length=0.0)
    base.update(kw)
    return MeltPoolConfig(**base)


def _droplet(sim, R, dim3):
    cfg = sim.cfg
    h, L = cfg.h, cfg.lx
    ax = [(np.arange(n) - 0.5) * h for n in sim.shape]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    ns = 8
    off = (np.arange(ns) + 0.5) / ns - 0.5
    a = np.zeros(sim.shape)
    for dx in off:
        for dz in off:
            for dy in (off if dim3 else [0.0]):
                r2 = (X + dx * h - L / 2) ** 2 + (Z + dz * h - L / 2) ** 2
                if dim3:
                    r2 = r2 + (Y + dy * h - L / 2) ** 2
                a += r2 < R * R
    sim.alpha[:] = a / ns ** (3 if dim3 else 2)
    K.energy_field(sim.alpha, sim.T, sim.m, cfg.rho_gas, cfg.cp_gas, sim.E)


@pytest.mark.parametrize("dim3,h,tol", [(False, 0.2e-3, 0.02), (True, 0.4e-3, 0.03)])
def test_laplace_pressure_jump(dim3, h, tol):
    """Static liquid drop: pressure jump sigma/R (2-D) or 2 sigma/R (3-D)."""
    L, R = 8e-3, 2e-3
    cfg = _quiet_cfg(two_d=not dim3, symmetry_y=False, lx=L, ly=L, lz=L, h=h,
                     substrate_thickness=0.0, T_initial=2000.0, T_ambient=2000.0)
    sim = MeltPoolSim(STEEL, Process(current=0.0), cfg)
    _droplet(sim, R, dim3)
    v0 = sim.interior(sim.alpha).sum()
    sim.run(2e-3, verbose=False)
    p, a = sim.interior(sim.p), sim.interior(sim.alpha)
    dp = p[a > 0.99].mean() - p[a < 0.01].mean()
    exact = STEEL.surface_tension / R * (2 if dim3 else 1)
    assert dp == pytest.approx(exact, rel=tol)
    assert sim.diagnostics()["umax"] < 0.05          # spurious currents stay small
    assert a.sum() == pytest.approx(v0, rel=1e-4)    # volume conserved to solver tolerance


def test_conduction_matches_error_function():
    """Two half-bars at different temperature: T(x, t) follows erf."""
    mat = STEEL.with_(cp_liquid=650.0, k_liquid=30.0, emissivity=0.0)
    cfg = _quiet_cfg(two_d=True, lx=20e-3, lz=2e-3, h=0.25e-3, substrate_thickness=2e-3,
                     surface_tension=False, k_gas=1e-9, T_initial=500.0, T_ambient=500.0)
    sim = MeltPoolSim(mat, Process(current=0.0), cfg)
    x = (np.arange(sim.nx + 2) - 0.5) * cfg.h
    sim.T[:] = np.where(x < 10e-3, 500.0, 1300.0)[:, None, None]
    K.energy_field(sim.alpha, sim.T, sim.m, cfg.rho_gas, cfg.cp_gas, sim.E)
    t_end = 0.3
    sim.run(t_end, verbose=False)
    a = mat.k_solid / (mat.rho * mat.cp_solid)
    exact = 900.0 + 400.0 * erf((x[1:-1] - 10e-3) / np.sqrt(4 * a * t_end))
    T = sim.interior(sim.T)[:, 0, 2]
    assert np.abs(T - exact).max() < 4.0


def test_metal_volume_is_conserved_while_depositing():
    cfg = MeltPoolConfig(lx=14e-3, ly=5e-3, lz=9e-3, h=0.5e-3, substrate_thickness=4e-3,
                         torch_x0=4e-3)
    sim = MeltPoolSim(STEEL, Process(), cfg)
    v0 = sim.diagnostics()["metal_volume"]
    sim.run(0.25, verbose=False)
    d = sim.diagnostics()
    assert np.isfinite(d["umax"]) and d["umax"] < 5.0
    assert d["Tmax"] > STEEL.T_liquidus                       # a pool has formed
    assert d["metal_volume"] - v0 == pytest.approx(sim.volume_fed, rel=1e-6)
    # fed volume tracks the wire feed (half domain); a little may still be in transit
    target = 0.5 * Process().volume_rate * sim.t
    assert sim.volume_fed == pytest.approx(target, rel=0.05)


def test_droplet_power_split_is_consistent():
    sim = MeltPoolSim(STEEL, Process(), MeltPoolConfig(lx=8e-3, ly=4e-3, lz=6e-3, h=0.5e-3))
    assert sim.P_surface + sim.P_droplets == pytest.approx(Process().power)
    assert 0 < sim.P_droplets < Process().power


@pytest.mark.parametrize("theta, tol", [(60.0, 8.0), (120.0, 8.0)])
def test_sessile_drop_takes_the_set_contact_angle(theta, tol):
    """A liquid half-disc on frozen metal, no gravity, settles to a circular cap at the contact angle."""
    h, R = 0.4e-3, 2e-3
    mat = STEEL.with_(k_solid=1e-9, k_liquid=1e-9, emissivity=0.0, viscosity=0.2)
    cfg = _quiet_cfg(two_d=True, symmetry_y=False, lx=12e-3, ly=12e-3, lz=6e-3, h=h, substrate_thickness=1.2e-3,
                     k_gas=1e-9, T_initial=1000.0, T_ambient=1000.0, contact_angle=theta)
    sim = MeltPoolSim(mat, Process(current=0.0), cfg)
    ks = sim.k_substrate
    ax = [(np.arange(n) - 0.5) * h for n in sim.shape]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    z0 = Z[0, 0, ks + 1] - 0.5 * h
    off = (np.arange(8) + 0.5) / 8 - 0.5
    a = np.zeros(sim.shape)
    for dx in off:
        for dz in off:
            a += ((X + dx * h - 6e-3) ** 2 + (Z + dz * h - z0) ** 2 < R * R) & (Z + dz * h > z0)
    a /= 64
    drop = a > 0
    sim.alpha[drop] = np.maximum(sim.alpha[drop], a[drop])
    sim.T[drop & (Z > z0)] = 2100.0
    K.energy_field(sim.alpha, sim.T, sim.m, cfg.rho_gas, cfg.cp_gas, sim.E)
    sim.run(0.15, verbose=False)
    al = sim.interior(sim.alpha)
    height = (al[:, 0, ks:].sum(axis=1) * h).max()
    width = al[:, 0, ks].sum() * h
    cap = np.degrees(2 * np.arctan(2 * height / width))
    assert abs(cap - theta) < tol


def test_surface_momentum_and_balanced_radial_traction():
    proc = Process()
    sim = MeltPoolSim(STEEL, proc, MeltPoolConfig())
    off = MeltPoolSim(STEEL, proc, MeltPoolConfig(droplet_impact=False))
    assert sim.arc_force - off.arc_force == pytest.approx(STEEL.rho * proc.volume_rate * sim.cfg.droplet_speed)
    shape = (14, 14, 8)
    zeros = np.zeros(shape)
    alpha = zeros.copy()
    alpha[:, :, :4] = 1.
    g = zeros.copy()
    g[:, :, 3:5] = 500.
    fx, fy, fz = (zeros.copy() for _ in range(3))
    K.interface_forces(alpha, alpha, zeros, zeros, zeros, np.ones(shape), g, zeros, zeros,
                       fx, fy, fz, STEEL.rho, 5., .001, 0., 0., 1800., .006, .006, 0., .002,
                       False, 0., .002, .004, np.zeros(shape[:2], dtype=int), STEEL.thermal_array(), 3., .002)
    assert np.max(fx) > 0 and np.max(fy) > 0
    assert np.allclose([fx.sum(), fy.sum(), fz.sum()], 0, atol=1e-9)

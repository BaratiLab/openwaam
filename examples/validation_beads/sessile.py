"""Sessile drop on frozen metal, 2-D, no gravity: the drop should settle to a circular cap at the set contact angle."""
import sys, numpy as np, time
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim
from openwaam.meltpool import kernels as K
def run(theta, h, R=2e-3, t=0.25, visc=0.2):
    mat = get_material("ER70S-6").with_(k_solid=1e-9, k_liquid=1e-9, emissivity=0.0, viscosity=visc)
    cfg = MeltPoolConfig(transfer="none", arc_pressure=False, lorentz=False, marangoni=False, evaporation=False, gravity=0.0, h_conv=0.0, far_field_length=0.0,
                         two_d=True, symmetry_y=False, lx=12e-3, ly=12e-3, lz=6e-3, h=h, substrate_thickness=1.2e-3, k_gas=1e-9,
                         T_initial=1000.0, T_ambient=1000.0, contact_angle=theta)
    sim = MeltPoolSim(mat, Process(current=0.0), cfg)
    ks = sim.k_substrate; ax = [(np.arange(n) - 0.5) * h for n in sim.shape]
    X, Y, Z = np.meshgrid(*ax, indexing="ij"); z0 = Z[0, 0, ks + 1] - 0.5 * h           # top of the plate
    ns = 8; off = (np.arange(ns) + 0.5) / ns - 0.5; a = np.zeros(sim.shape)
    for dx in off:
        for dz in off:
            a += ((X + dx * h - 6e-3) ** 2 + (Z + dz * h - z0) ** 2 < R * R) & (Z + dz * h > z0)
    a /= ns * ns
    drop = a > 0
    sim.alpha[drop] = np.maximum(sim.alpha[drop], a[drop]); sim.T[drop & (Z > z0)] = 2100.0
    K.energy_field(sim.alpha, sim.T, sim.m, cfg.rho_gas, cfg.cp_gas, sim.E)
    sim.run(t, verbose=False)
    al = sim.interior(sim.alpha); ksi = ks
    above = al[:, 0, ksi:].sum(axis=1) * h if al.shape[1] == 1 else al[:, al.shape[1] // 2, ksi:].sum(axis=1) * h
    Hh = above.max(); W = (al[:, 0 if al.shape[1] == 1 else al.shape[1] // 2, ksi] ).sum() * h      # wetted length = liquid in the first row
    area = above.sum() * h
    th = np.degrees(2 * np.arctan(2 * Hh / W))
    return dict(theta_set=theta, h_mm=h * 1e3, height_mm=Hh * 1e3, width_mm=W * 1e3, theta_cap=float(th), area_ratio=float(area / (0.5 * np.pi * R * R)), umax=sim.diagnostics()["umax"])
if __name__ == "__main__":
    for h in (0.4e-3, 0.2e-3):
        for th in (60.0, 90.0, 120.0):
            t = time.time(); print(run(th, h), round(time.time() - t), "s", flush=True)

"""Verification figure: four comparisons with analytic solutions."""

import json
import sys

import matplotlib
import numpy as np
from scipy.special import erf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import FIGURES, REPO, TABLES

sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_meltpool as TM
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolSim
from openwaam.meltpool import kernels as K
from openwaam.partscale import InherentStrainModel, ThermalConfig, ThermalModel
from openwaam.robot import Toolpath, plan_tcp_trajectory

STEEL = get_material("ER70S-6")
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9.5,
        "font.family": ["Inter", "DejaVu Sans"]
        if "Inter" in matplotlib.font_manager.get_font_names()
        else ["DejaVu Sans"],
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.5))
out = {}
# (a) Laplace pressure jump, 2-D
L, R = 8e-3, 2e-3
errs = []
for h in (0.4e-3, 0.2e-3, 0.1e-3):
    cfg = TM._quiet_cfg(
        two_d=True,
        symmetry_y=False,
        lx=L,
        ly=L,
        lz=L,
        h=h,
        substrate_thickness=0.0,
        T_initial=2000.0,
        T_ambient=2000.0,
    )
    sim = MeltPoolSim(STEEL, Process(current=0.0), cfg)
    TM._droplet(sim, R, False)
    sim.run(2e-3, verbose=False)
    p, a = sim.interior(sim.p), sim.interior(sim.alpha)
    dp = p[a > 0.99].mean() - p[a < 0.01].mean()
    errs.append((R / h, abs(dp / (STEEL.surface_tension / R) - 1), sim.diagnostics()["umax"]))
errs = np.array(errs)
out["laplace"] = errs.tolist()
ax[0].loglog(errs[:, 0], 100 * errs[:, 1], "o-", color="#d9622b")
ax[0].set_xlabel("cells per drop radius")
ax[0].set_ylabel("error in pressure jump (%)")
ax[0].set_title("(a) Static drop: Laplace pressure, 2-D", loc="left")
ax[0].grid(alpha=0.3, which="both")
# (b) conduction between two half bars
mat = STEEL.with_(cp_liquid=650.0, k_liquid=30.0, emissivity=0.0)
cfg = TM._quiet_cfg(
    two_d=True,
    lx=20e-3,
    lz=2e-3,
    h=0.25e-3,
    substrate_thickness=2e-3,
    surface_tension=False,
    k_gas=1e-9,
    T_initial=500.0,
    T_ambient=500.0,
)
sim = MeltPoolSim(mat, Process(current=0.0), cfg)
x = (np.arange(sim.nx + 2) - 0.5) * cfg.h
sim.T[:] = np.where(x < 10e-3, 500.0, 1300.0)[:, None, None]
K.energy_field(sim.alpha, sim.T, sim.m, cfg.rho_gas, cfg.cp_gas, sim.E)
sim.run(0.3, verbose=False)
al = mat.k_solid / (mat.rho * mat.cp_solid)
exact = 900.0 + 400.0 * erf((x[1:-1] - 10e-3) / np.sqrt(4 * al * 0.3))
T = sim.interior(sim.T)[:, 0, 2]
out["erf_max_err_K"] = float(np.abs(T - exact).max())
ax[1].plot(x[1:-1] * 1e3, exact, "k-", lw=1, label="error-function solution")
ax[1].plot(x[1:-1][::3] * 1e3, T[::3], "o", ms=3, color="#d9622b", label="melt-pool solver")
ax[1].set_xlabel("x (mm)")
ax[1].set_ylabel("temperature (K)")
ax[1].legend(fontsize=8)
ax[1].set_title("(b) Conduction between two half-bars, t = 0.3 s", loc="left")
# (c) Rosenthal
mat = STEEL.with_(cp_liquid=650.0, k_liquid=30.0, latent_fusion=0.0, emissivity=0.0)
P, v = 1000.0, 5e-3
proc = Process(current=100, voltage=10, efficiency=1.0, travel_speed=v)
tp = Toolpath(travel_speed=v)
tp.weld([[0, 0, 0], [0.05, 0, 0]])
tr = plan_tcp_trajectory(tp, ds=1e-3, accel=100)
cfg = ThermalConfig.legacy(
    voxel=1e-3,
    voxel_z=1e-3,
    substrate_thickness=18e-3,
    substrate_margin=22e-3,
    deposit=False,
    h_conv=0,
    h_base=0,
    goldak_a=1.5e-3,
    goldak_b=1.5e-3,
    goldak_cf=1.5e-3,
    goldak_cr=1.5e-3,
    goldak_ff=1.0,
    final_cooling=0,
)
m = ThermalModel(mat, proc, tr, 6e-3, 2e-3, cfg)
m.run(t_end=tr.t[-1] - 0.2, verbose=False)
k = 30.0
a_ = k / (mat.rho * mat.cp_solid)
xt = tr.position(m.t)[0]
X, Y, Z = np.meshgrid(m.centres(0), m.centres(1), m.centres(2), indexing="ij")
xi = X - xt
Rr = np.sqrt(xi**2 + Y**2 + Z**2)
exact = 300 + P / (2 * np.pi * k * Rr) * np.exp(-v * (xi + Rr) / (2 * a_))
sel = (Rr > 5e-3) & (Rr < 15e-3) & (Z > -10e-3)
err = np.abs(m.T - exact)[sel] / (exact[sel] - 300 + 50)
out["rosenthal"] = {"mean": float(err.mean()), "max": float(err.max())}
j = int(np.argmin(np.abs(m.centres(1))))
kz = int(np.argmin(np.abs(m.centres(2) + 0.5e-3)))
xs = m.centres(0) - xt
far = np.abs(xs) > 4e-3
ax[2].plot(xs[far & (xs < 0)] * 1e3, exact[:, j, kz][far & (xs < 0)], "k-", lw=1, label="Rosenthal")
ax[2].plot(xs[far & (xs > 0)] * 1e3, exact[:, j, kz][far & (xs > 0)], "k-", lw=1)
ax[2].plot(
    xs[far][::2] * 1e3,
    m.T[:, j, kz][far][::2],
    "o",
    ms=3,
    color="#d9622b",
    label="part-scale model, 1 mm voxels",
)
ax[2].set_xlim(-30, 15)
ax[2].set_ylim(300, 1400)
ax[2].set_xlabel("distance ahead of the source (mm)")
ax[2].set_ylabel("temperature (K)")
ax[2].legend(fontsize=8, loc="upper right")
ax[2].set_title("(c) Moving point source on a thick plate", loc="left")
# (d) bimetal strip
ne, n1, n2 = 50, 1, 2
Ls, h1, h2, e = 0.1, 2e-3, 4e-3, -1e-3
act = np.ones((ne, 1, n1 + n2), bool)
grp = -np.ones(act.shape, int)
grp[:, :, n2:] = 0
fem = InherentStrainModel(
    STEEL.with_(poisson=0.0), act, grp, (Ls / ne, 2e-3, h1 / n1), inherent_strain=(e, 0, 0)
)
r = fem.run(clamp="bottom")
xx = np.arange(ne + 1) * Ls / ne
w = r.u[:, 0, 0, 2]
c = (xx > 0.25 * Ls) & (xx < 0.75 * Ls)
kap = 2 * np.polyfit(xx[c], w[c], 2)[0]
kex = 6 * e * h1 * h2 / (h1 + h2) ** 3
out["bimetal_rel_err"] = float(abs(abs(kap) / abs(kex) - 1))
ref = 0.5 * np.sign(kap) * abs(kex) * (xx - Ls / 2) ** 2
ref += w[len(w) // 2] - ref[len(w) // 2]
ax[3].plot(xx * 1e3, ref * 1e6, "k-", lw=1, label="beam theory")
ax[3].plot(xx[::2] * 1e3, w[::2] * 1e6, "o", ms=3, color="#d9622b", label="inherent-strain model")
ax[3].set_xlabel("x (mm)")
ax[3].set_ylabel("deflection (µm)")
ax[3].legend(fontsize=8)
ax[3].set_title("(d) Strip with a shrinking layer, released", loc="left")
fig.tight_layout()
fig.savefig(FIGURES / "verification.pdf", metadata={"CreationDate": None})
fig.savefig(FIGURES / "verification.png", dpi=160)

(TABLES / "verif.json").write_text(json.dumps(out, indent=1) + "\n")

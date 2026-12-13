"""Melt-pool scale solver: free-surface flow with heat transfer and phase change.

One-fluid volume-of-fluid formulation on a uniform staggered grid:

* incompressible Navier-Stokes, projection method, variable density
* THINC/WLIC volume-of-fluid advection, enthalpy advected with the same fluxes
* enthalpy method for melting/solidification, Darcy damping in the mushy zone
* continuum surface force: surface tension, Marangoni shear, arc pressure
* analytical Lorentz force, buoyancy
* Gaussian arc heat flux; convection, radiation and evaporation losses
* metal transfer as discrete droplets detached at the wire feed rate

See docs/theory.md for the equations and docs/validation.md for what has and
has not been checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..materials import Material
from ..process import Process
from . import kernels as K

MU0 = 4e-7 * np.pi


@dataclass
class MeltPoolConfig:
    """Domain, physics switches and numerical settings of the melt-pool solver. SI units."""
    lx: float = 24e-3
    ly: float = 6e-3
    lz: float = 9e-3
    h: float = 0.3e-3
    substrate_thickness: float = 4e-3
    two_d: bool = False          # x-z slice (one cell in y)
    symmetry_y: bool = True      # 3-D: model half the bead, torch on the y = 0 plane
    slab_width: float = 6e-3     # 2-D only: width the arc/feed is spread over
    # shielding gas (treated as incompressible; density is a numerical choice,
    # larger than real hot argon to keep the pressure solve well conditioned)
    rho_gas: float = 5.0
    cp_gas: float = 520.0
    k_gas: float = 0.05
    mu_gas: float = 5e-5
    # The arc plasma flow is not modelled. Velocity on gas-dominated faces
    # (metal fraction below one half) is relaxed toward rest over this time,
    # so the gas only transmits pressure and makes room for the metal: the
    # role the void region plays in one-fluid free-surface codes. Without it
    # sub-grid films ride the gas across the plate. 0 switches it off.
    gas_relaxation_time: float = 1e-4
    T_ambient: float = 300.0
    T_initial: float = 300.0
    h_conv: float = 20.0
    # torch
    torch_x0: float = 5e-3
    torch_y0: float = 0.0
    arc_on_time: float = 1e9     # arc and feed stop after this time
    sigma_q: float = 2.5e-3      # Gaussian radius of the heat flux
    sigma_p: float = 2.5e-3      # Gaussian radius of the arc pressure
    sigma_j: float = 2.0e-3      # Gaussian radius of the current density
    arc_shear: bool = False
    tau_max: float | None = None           # Pa
    sigma_tau: float | None = None         # m, radius of maximum tangential stress
    droplet_impact: bool = True            # 0.15 already adds pressure in surface mode
    arc_pressure: bool = True
    lorentz: bool = True
    marangoni: bool = True
    evaporation: bool = True
    surface_tension: bool = True
    # contact line on frozen metal: "neutral" = 90 degree contact angle (the
    # solid is a wall for the surface-tension force); "complete" = the liquid
    # wets solid metal fully and spreading is limited only by freezing
    wetting: str = "neutral"
    # contact angle on frozen metal in degrees, through the liquid, used with
    # wetting = "neutral": 90 is the neutral wall; smaller wets, larger does not
    contact_angle: float = 90.0
    gravity: float = -9.81
    # metal transfer: "surface" feeds metal continuously onto the pool under the
    # wire (robust on any grid); "droplets" launches resolved droplets (needs
    # h <= droplet_diameter / 8); "none" is an autogenous arc
    transfer: str = "surface"
    transfer_radius: float | None = None    # default 0.75 x wire diameter
    droplet_diameter: float | None = None   # default 1.2 x wire diameter
    droplet_speed: float = 1.0
    # Existing 2400 K steel estimate. Temperature depends on shielding gas
    # (Yamazaki et al., two-colour pyrometry of metal droplets in GMA welding).
    droplet_superheat: float = 600.0        # K above liquidus
    arc_length: float = 3e-3
    # numerics
    cfl: float = 0.25
    dt_max: float = 2e-4
    # Mushy zone. Metal stops flowing altogether once its solid fraction reaches
    # coherency_fraction. 0.3 with a drag constant of 1e9 was chosen on one measured
    # bead and checked on two more (docs/validation.md); before 0.7 these were 0.95 and 1e7.
    darcy_constant: float = 1e9
    coherency_fraction: float = 0.3
    thinc_beta: float = 2.5
    smooth_passes: int = 2
    remove_flotsam: bool = True    # recycle detached sub-grid wisps of metal through the feed
    height_function: bool = True   # height-function curvature where the stencil allows
    p_tol: float = 1e-5
    p_maxit: int = 2000
    far_field_length: float = 8e-3   # conduction distance to ambient through cut walls; 0 = adiabatic


@njit(cache=True)
def _spawn(alpha, E, T, u, v, w, xc, yc, zc, R, two_d, Td, ud, wd, mat, rho_g, cp_g, h):
    nx, ny, nz = alpha.shape
    i0 = max(1, int((xc - R) / h))
    i1 = min(nx - 2, int((xc + R) / h) + 2)
    j0 = max(1, int((yc - R) / h))
    j1 = min(ny - 2, int((yc + R) / h) + 2)
    if two_d:
        j0, j1 = 1, 1
    k0 = max(1, int((zc - R) / h))
    k1 = min(nz - 2, int((zc + R) / h) + 2)
    ns = 4
    added = 0.0
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            for k in range(k0, k1 + 1):
                cnt = 0
                for a in range(ns):
                    x = (i - 1 + (a + 0.5) / ns) * h - xc
                    for b in range(ns):
                        y = 0.0 if two_d else (j - 1 + (b + 0.5) / ns) * h - yc
                        for c in range(ns):
                            z = (k - 1 + (c + 0.5) / ns) * h - zc
                            if x * x + y * y + z * z <= R * R:
                                cnt += 1
                f = cnt / (ns ** 3)
                if f > alpha[i, j, k]:
                    da = f - alpha[i, j, k]
                    E[i, j, k] += da * (mat[0] * K.h_metal(Td, mat) - rho_g * cp_g * T[i, j, k])
                    alpha[i, j, k] = f
                    added += da
                    if f > 0.5:
                        u[i, j, k] = ud
                        u[i + 1, j, k] = ud
                        v[i, j, k] = 0.0
                        v[i, j + 1, k] = 0.0
                        w[i, j, k] = wd
                        w[i, j, k + 1] = wd
    return added


@njit(cache=True)
def _deposit(alpha, E, T, ks, xt, yt, rd, dvol, two_d, Td, mat, rho_g, cp_g, h):
    """Add dvol (in cell volumes) of metal at Td onto the pool surface under
    the wire, Gaussian-weighted over the columns within 2.5 rd."""
    nx, ny, nz = alpha.shape
    i0 = max(1, int((xt - 2.5 * rd) / h) + 1)
    i1 = min(nx - 2, int((xt + 2.5 * rd) / h) + 1)
    if two_d:
        j0, j1 = 1, 1
    else:
        j0 = max(1, int((yt - 2.5 * rd) / h) + 1)
        j1 = min(ny - 2, int((yt + 2.5 * rd) / h) + 1)
    wsum = 0.0
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            x = (i - 0.5) * h - xt
            y = 0.0 if two_d else (j - 0.5) * h - yt
            wsum += np.exp(-(x * x + y * y) / (2.0 * rd * rd))
    if wsum <= 0.0:
        return 0.0
    added = 0.0
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            x = (i - 0.5) * h - xt
            y = 0.0 if two_d else (j - 0.5) * h - yt
            rem = dvol * np.exp(-(x * x + y * y) / (2.0 * rd * rd)) / wsum
            k = max(ks[i, j], 1)
            while rem > 0.0 and k <= nz - 3:
                room = 1.0 - alpha[i, j, k]
                if room > 0.0:
                    da = min(room, rem)
                    E[i, j, k] += da * (mat[0] * K.h_metal(Td, mat) - rho_g * cp_g * T[i, j, k])
                    alpha[i, j, k] += da
                    rem -= da
                    added += da
                k += 1
    return added


class MeltPoolSim:
    """Free-surface melt-pool simulation of one bead.

    Create it from a material, a process and a config, call ``run(t_end)``,
    then read ``bead_metrics()``, ``pool_dimensions()`` and ``diagnostics()``
    or write the fields with ``to_vtk(path)``.
    """
    def __init__(self, material: Material, process: Process, cfg: MeltPoolConfig | None = None):
        self.mat = material
        self.proc = process
        self.cfg = cfg = cfg or MeltPoolConfig()
        h = cfg.h
        self.nx = int(round(cfg.lx / h))
        self.ny = 1 if cfg.two_d else int(round(cfg.ly / h))
        self.nz = int(round(cfg.lz / h))
        shp = (self.nx + 2, self.ny + 2, self.nz + 2)
        self.shape = shp
        z = lambda: np.zeros(shp)
        self.alpha, self.T, self.E, self.p = z(), z(), z(), z()
        self.u, self.v, self.w = z(), z(), z()
        self._us, self._vs, self._ws = z(), z(), z()
        self._bx, self._by, self._bz = z(), z(), z()
        self._fx, self._fy, self._fz = z(), z(), z()
        self._n1, self._n2, self._n3 = z(), z(), z()
        self._gm, self._kap, self._als, self._tmp, self._khf = z(), z(), z(), z(), z()
        self._wg = [z(), z(), z()]
        self._Fa, self._FE, self._Fc = z(), z(), z()
        self._rhs, self._r, self._z, self._q, self._Ap, self._dinv = z(), z(), z(), z(), z(), z()
        self._dE = z()
        self._g, self._Tn = z(), z()
        self._phi, self._known, self._gmf = z(), z(), z()
        self._ks = np.zeros(shp[:2], dtype=np.int64)
        self.Tpeak = z()

        self.m = material.thermal_array()
        ksub = int(round(cfg.substrate_thickness / h))
        self.k_substrate = ksub
        self.alpha[:, :, : ksub + 1] = 1.0
        self.T[:] = cfg.T_initial
        K.energy_field(self.alpha, self.T, self.m, cfg.rho_gas, cfg.cp_gas, self.E)
        self.Tpeak[:] = self.T

        self.t = 0.0
        self.nstep = 0
        self._pending = 0.0
        self.n_droplets = 0
        self.history: list[dict] = []
        self.T_cap = material.T_boil + 300.0

        # feed bookkeeping
        if cfg.transfer not in ("surface", "droplets", "none"):
            raise ValueError("transfer must be 'surface', 'droplets' or 'none'")
        d = cfg.droplet_diameter or 1.2 * process.wire_diameter
        self.droplet_radius = 0.5 * d
        self.transfer_radius = cfg.transfer_radius or 0.75 * process.wire_diameter
        if cfg.two_d:
            self._domain_feed = process.volume_rate * h / cfg.slab_width
            self._drop_volume = np.pi * self.droplet_radius ** 2 * h
        else:
            sym = 0.5 if cfg.symmetry_y else 1.0
            self._domain_feed = process.volume_rate * sym
            self._drop_volume = 4.0 / 3.0 * np.pi * self.droplet_radius ** 3 * sym
        self.T_drop = material.T_liquidus + cfg.droplet_superheat
        self.volume_fed = 0.0
        self.volume_recycled = 0.0
        # hooks for an external driver (robot co-simulation): torch position in
        # domain coordinates and arc on/off; None means "follow the config"
        self.torch_override = None
        self.arc_override = None
        self.set_arc(process.current)
        self._fill()

    # ------------------------------------------------------------------ BCs
    def _fill_scalar(self, a, top=None):
        a[0] = a[1]
        a[-1] = a[-2]
        a[:, 0] = a[:, 1]
        a[:, -1] = a[:, -2]
        a[:, :, 0] = a[:, :, 1]
        a[:, :, -1] = a[:, :, -2] if top is None else top

    def _fill(self):
        cfg = self.cfg
        self._fill_scalar(self.alpha, top=0.0)
        self._fill_scalar(self.T, top=cfg.T_ambient)
        self.E[:, :, -1] = cfg.rho_gas * cfg.cp_gas * cfg.T_ambient
        for e in (self.E,):
            e[0] = e[1]; e[-1] = e[-2]; e[:, 0] = e[:, 1]; e[:, -1] = e[:, -2]; e[:, :, 0] = e[:, :, 1]
        u, v, w = self.u, self.v, self.w
        u[0] = 0.0; u[1] = 0.0; u[-1] = 0.0
        u[:, 0] = u[:, 1]; u[:, -1] = u[:, -2]; u[:, :, 0] = u[:, :, 1]; u[:, :, -1] = u[:, :, -2]
        v[:, 0] = 0.0; v[:, 1] = 0.0; v[:, -1] = 0.0
        v[0] = v[1]; v[-1] = v[-2]; v[:, :, 0] = v[:, :, 1]; v[:, :, -1] = v[:, :, -2]
        w[:, :, 0] = 0.0; w[:, :, 1] = 0.0
        w[0] = w[1]; w[-1] = w[-2]; w[:, 0] = w[:, 1]; w[:, -1] = w[:, -2]

    # --------------------------------------------------------------- helpers
    def set_arc(self, current, voltage=None):
        """Set the instantaneous arc current (and voltage). Heat flux, arc
        pressure and Lorentz force follow; the wire feed does not change."""
        cfg, material, process = self.cfg, self.mat, self.proc
        self.current = float(current)
        self.voltage = float(process.voltage if voltage is None else voltage)
        power = (process.power if process.arc_power_W is not None else
                 process.efficiency * self.voltage * self.current)
        if cfg.transfer != "none":
            dh = float(material.enthalpy(self.T_drop) - material.enthalpy(cfg.T_ambient))
            self.P_droplets = material.rho * process.volume_rate * dh
        else:
            self.P_droplets = 0.0
        self.P_surface = max(power - self.P_droplets, 0.0)
        if cfg.two_d:
            self._q0 = self.P_surface / (np.sqrt(2 * np.pi) * cfg.sigma_q * cfg.slab_width)
        else:
            self._q0 = self.P_surface / (2 * np.pi * cfg.sigma_q ** 2)
        self._p_arc = MU0 * self.current ** 2 / (4 * np.pi ** 2 * cfg.sigma_j ** 2)
        self._lor = MU0 * self.current ** 2 / (4 * np.pi ** 2)
        # Experimental surrogate. Parvez (2026), Comparative Analysis of the
        # Weld Pools, DC single-electrode GTAW: 2.7 Pa at 130 A. The magnetic
        # pressure and sqrt(I) radius scalings here are engineering assumptions.
        # No validated GMAW range. Override both for measured torch profiles.
        scale = abs(self.current) / 130.
        self._sigma_tau = cfg.sigma_tau if cfg.sigma_tau is not None else cfg.sigma_p * np.sqrt(max(scale, 1.e-12))
        self._tau = cfg.tau_max if cfg.tau_max is not None else 2.7 * scale
        if self._sigma_tau <= 0 or self._tau < 0:
            raise ValueError("sigma_tau must be positive and tau_max nonnegative")
        if cfg.transfer == "surface" and cfg.droplet_impact:
            # droplet impact momentum, applied as an extra pressure on the pool
            self._p_arc += (material.rho * process.volume_rate * cfg.droplet_speed
                            / (2 * np.pi * cfg.sigma_p ** 2))

    @property
    def arc_force(self):
        """Total force the arc and the metal transfer put on the pool, N. The
        torch feels the same force in the opposite direction."""
        return self._p_arc * 2 * np.pi * self.cfg.sigma_p ** 2

    def torch_position(self, t=None):
        if self.torch_override is not None:
            return float(self.torch_override[0]), float(self.torch_override[1])
        t = self.t if t is None else t
        tt = min(t, self.cfg.arc_on_time)
        return self.cfg.torch_x0 + self.proc.travel_speed * tt, self.cfg.torch_y0

    @property
    def arc_on(self):
        if self.arc_override is not None:
            return bool(self.arc_override)
        return self.t < self.cfg.arc_on_time

    def surface_height(self, x, y, radius=None):
        """Height of the metal surface above the bottom of the domain, averaged
        over a disc under the wire (what the arc 'sees')."""
        h = self.cfg.h
        r = radius if radius is not None else self.transfer_radius
        a = self.interior(self.alpha)
        i0, i1 = max(int((x - r) / h), 0), min(int((x + r) / h) + 1, self.nx)
        if self.cfg.two_d:
            j0, j1 = 0, 1
        else:
            j0, j1 = max(int((y - r) / h), 0), min(int((y + r) / h) + 1, self.ny)
        if i1 <= i0 or j1 <= j0:
            return self.cfg.substrate_thickness
        return float(a[i0:i1, j0:j1, :].sum(axis=2).mean() * h)

    def stable_dt(self):
        cfg, m = self.cfg, self.mat
        h = cfg.h
        umax = max(np.abs(self.u).max(), np.abs(self.v).max(), np.abs(self.w).max(), 1e-9)
        dt = min(cfg.dt_max, cfg.cfl * h / umax)
        if cfg.surface_tension:
            dt = min(dt, 0.7 * np.sqrt(0.5 * (m.rho + cfg.rho_gas) * h ** 3 / (2 * np.pi * m.surface_tension)))
        nu = max(m.viscosity / m.rho, cfg.mu_gas / cfg.rho_gas)
        dt = min(dt, 0.15 * h * h / nu)
        a_th = max(m.k_liquid / (m.rho * m.cp_solid), cfg.k_gas / (cfg.rho_gas * cfg.cp_gas))
        dt = min(dt, 0.15 * h * h / a_th)
        return dt

    # ------------------------------------------------------------------ step
    def step(self, dt=None):
        cfg, m, mat = self.cfg, self.m, self.mat
        h = cfg.h
        if dt is None:
            dt = self.stable_dt()
        xt, yt = self.torch_position()
        on = self.arc_on
        two_d = cfg.two_d
        if two_d:
            yt = 0.5 * h

        # interface geometry
        self._fill()
        K.smooth(self.alpha, self._als, self._tmp, cfg.smooth_passes)
        K.normals_curvature(self._als, h, self._n1, self._n2, self._n3, self._gm, self._kap)
        K.surface_index(self.alpha, self._ks)

        # metal transfer
        if on and cfg.transfer == "droplets":
            self._pending += self._domain_feed * dt
            if self._pending >= self._drop_volume:
                self._spawn_droplet(xt, yt)
                self._fill()
        elif on and cfg.transfer == "surface":
            self._pending += self._domain_feed * dt
            added = _deposit(self.alpha, self.E, self.T, self._ks, xt, yt, self.transfer_radius,
                             self._pending / h ** 3, two_d, self.T_drop, m, cfg.rho_gas,
                             cfg.cp_gas, h)
            self._pending -= added * h ** 3
            self.volume_fed += added * h ** 3
            K.temperature_field(self.E, self.alpha, m, cfg.rho_gas, cfg.cp_gas, self.T,
                                0.5 * cfg.T_ambient, self.T_cap)
            self._fill()

        # forces and momentum. The force geometry comes from the liquid/gas
        # indicator phi; the advection weights and the heat losses keep using
        # the metal/gas geometry computed above.
        np.divide(np.abs(self._n1), np.abs(self._n1) + np.abs(self._n2) + np.abs(self._n3) + 1e-12, out=self._wg[0])
        np.divide(np.abs(self._n2), np.abs(self._n1) + np.abs(self._n2) + np.abs(self._n3) + 1e-12, out=self._wg[1])
        np.divide(np.abs(self._n3), np.abs(self._n1) + np.abs(self._n2) + np.abs(self._n3) + 1e-12, out=self._wg[2])
        if cfg.wetting == "neutral":
            K.extend_into_solid(self.alpha, self.T, 0.5 * (mat.T_solidus + mat.T_liquidus),
                                self._phi, self._known, 5,
                                0.0 if cfg.contact_angle == 90.0 else 1.0 / np.tan(np.radians(cfg.contact_angle)))
            K.smooth(self._phi, self._als, self._tmp, cfg.smooth_passes)
            K.normals_curvature(self._als, h, self._n1, self._n2, self._n3, self._gmf, self._kap)
            gmf = self._gmf
        else:
            self._phi[:] = self.alpha
            gmf = self._gm
        if cfg.height_function:
            K.height_function_curvature(self._phi, self._n1, self._n2, self._n3, h, self._khf)
        else:
            self._khf[:] = 1e30
        K.interface_forces(
            self.alpha, self._phi, self.T, self._n1, self._n2, self._n3, gmf, self._kap, self._khf,
            self._fx, self._fy, self._fz, mat.rho, cfg.rho_gas, h,
            mat.surface_tension if cfg.surface_tension else 0.0,
            mat.dsigma_dT if (cfg.marangoni and cfg.surface_tension) else 0.0,
            mat.T_liquidus, xt, yt,
            self._p_arc if (on and cfg.arc_pressure) else 0.0, cfg.sigma_p, two_d,
            self._lor if (on and cfg.lorentz) else 0.0, cfg.sigma_j,
            cfg.substrate_thickness, self._ks, m,
            self._tau if on and cfg.arc_shear else 0., self._sigma_tau)
        K.predictor(self.u, self.v, self.w, self._us, self._vs, self._ws, self.alpha, self.T,
                    self._fx, self._fy, self._fz, self._bx, self._by, self._bz,
                    m, cfg.rho_gas, mat.viscosity, cfg.mu_gas, h, dt, cfg.darcy_constant,
                    cfg.gravity, mat.expansion,
                    1.0 / cfg.gas_relaxation_time if cfg.gas_relaxation_time > 0 else 0.0,
                    cfg.coherency_fraction)
        K.divergence(self._us, self._vs, self._ws, h, self._rhs)
        self._rhs *= -1.0 / dt
        its, res = K.pressure_solve(self.p, self._rhs, self._bx, self._by, self._bz, h,
                                    cfg.p_tol, cfg.p_maxit, self._r, self._z, self._q,
                                    self._Ap, self._dinv)
        K.correct(self.u, self.v, self.w, self._us, self._vs, self._ws, self.p,
                  self._bx, self._by, self._bz, h, dt)
        self._fill()

        # volume fraction + enthalpy transport
        vel = (self.u, self.v, self.w)
        order = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)][self.nstep % 6]
        np.greater(self.alpha, 0.5, out=self._g, casting="unsafe")
        self._Tn[:] = self.T
        for d in order:
            if two_d and d == 1:
                continue
            K.advect_sweep(self.alpha, self.E, self.T, vel[d], self._wg[d], d, dt / h, m,
                           cfg.rho_gas, cfg.cp_gas, cfg.thinc_beta, self._Fa, self._FE, self._Fc,
                           self._g, self._Tn)
            np.clip(self.alpha, 0.0, 1.0, out=self.alpha)
            self._fill_scalar(self.alpha, top=0.0)
            K.temperature_field(self.E, self.alpha, m, cfg.rho_gas, cfg.cp_gas, self.T,
                                0.5 * cfg.T_ambient, self.T_cap)
            self._fill_scalar(self.T, top=cfg.T_ambient)
        self.alpha[self.alpha < 1e-7] = 0.0
        self.alpha[self.alpha > 1 - 1e-7] = 1.0
        if cfg.remove_flotsam:
            self._fill_scalar(self.alpha, top=0.0)
            rem = K.remove_flotsam(self.alpha, self.E, self.T, m, cfg.rho_gas, cfg.cp_gas) * h ** 3
            self.volume_recycled += rem
            if cfg.transfer != "none":
                self._pending += rem      # fed back in under the wire
                self.volume_fed -= rem

        # conduction and heat sources
        K.surface_index(self.alpha, self._ks)
        K.energy_sources(self.E, self.alpha, self.T, self._gm, self._ks, m, cfg.rho_gas,
                         cfg.cp_gas, cfg.k_gas, h, dt, xt, yt, self._q0 if on else 0.0,
                         cfg.sigma_q, two_d, cfg.T_ambient, cfg.h_conv, mat.emissivity,
                         cfg.evaporation, mat.T_boil, mat.latent_vapor, mat.molar_mass,
                         cfg.far_field_length, (cfg.symmetry_y and not two_d), self._dE, self._tmp)
        K.temperature_field(self.E, self.alpha, m, cfg.rho_gas, cfg.cp_gas, self.T,
                            0.5 * cfg.T_ambient, self.T_cap)
        metal = self.alpha > 0.5
        np.maximum(self.Tpeak, np.where(metal, self.T, 0.0), out=self.Tpeak)

        self.t += dt
        self.nstep += 1
        self._last = (dt, its, res)
        return dt

    def _spawn_droplet(self, xt, yt):
        cfg = self.cfg
        h = cfg.h
        R = self.droplet_radius
        i = min(max(int(xt / h) + 1, 1), self.nx)
        j = 1 if cfg.two_d else min(max(int(yt / h) + 1, 1), self.ny)
        zs = self._ks[i, j] * h
        zc = min(zs + cfg.arc_length + R, cfg.lz - R - 2 * h)
        added = _spawn(self.alpha, self.E, self.T, self.u, self.v, self.w, xt, yt, zc, R,
                       cfg.two_d, self.T_drop, self.proc.travel_speed, -cfg.droplet_speed,
                       self.m, cfg.rho_gas, cfg.cp_gas, h)
        self._pending -= added * h ** 3
        self.volume_fed += added * h ** 3
        self.n_droplets += 1
        K.temperature_field(self.E, self.alpha, self.m, cfg.rho_gas, cfg.cp_gas, self.T,
                            0.5 * cfg.T_ambient, self.T_cap)

    # ------------------------------------------------------------------- run
    def run(self, t_end, log_every=200, callback=None, callback_dt=None, verbose=True):
        next_cb = self.t
        while self.t < t_end - 1e-12:
            dt = min(self.stable_dt(), t_end - self.t)
            self.step(dt)
            if self.nstep % log_every == 0:
                d = self.diagnostics()
                self.history.append(d)
                if verbose:
                    print(f"t={d['t']*1e3:8.2f} ms  dt={d['dt']*1e6:6.1f} us  umax={d['umax']:.3f} m/s  "
                          f"Tmax={d['Tmax']:.0f} K  pool={d['pool_volume']*1e9:.2f} mm3  "
                          f"upool={d['u_pool_max']:.3f} m/s  cg={d['cg_iters']}", flush=True)
                if not np.isfinite(d["umax"]):
                    raise FloatingPointError("melt-pool solver diverged")
            if callback is not None and callback_dt is not None and self.t >= next_cb:
                callback(self)
                next_cb += callback_dt
        return self

    # ---------------------------------------------------------------- output
    def interior(self, a):
        return a[1:-1, 1:-1, 1:-1]

    def cell_velocity(self):
        u, v, w = self.u, self.v, self.w
        uc = 0.5 * (u[1:-1, 1:-1, 1:-1] + u[2:, 1:-1, 1:-1])
        vc = 0.5 * (v[1:-1, 1:-1, 1:-1] + v[1:-1, 2:, 1:-1])
        wc = 0.5 * (w[1:-1, 1:-1, 1:-1] + w[1:-1, 1:-1, 2:])
        return np.stack([uc, vc, wc], axis=-1)

    def liquid_mask(self):
        return (self.interior(self.alpha) > 0.5) & (self.interior(self.T) > self.mat.T_solidus)

    def diagnostics(self):
        h3 = self.cfg.h ** 3
        a = self.interior(self.alpha)
        T = self.interior(self.T)
        fl = np.clip((T - self.mat.T_solidus) / (self.mat.T_liquidus - self.mat.T_solidus), 0, 1)
        dt, its, res = getattr(self, "_last", (0.0, 0, 0.0))
        liq = self.liquid_mask()
        vel = self.cell_velocity()
        speed = np.linalg.norm(vel, axis=-1)
        return dict(
            t=self.t, dt=dt, cg_iters=its, cg_res=res,
            umax=float(max(np.abs(self.u).max(), np.abs(self.v).max(), np.abs(self.w).max())),
            u_pool_max=float(speed[liq].max()) if liq.any() else 0.0,
            Tmax=float(T[a > 0.5].max()) if (a > 0.5).any() else float(T.max()),
            metal_volume=float(a.sum() * h3),
            pool_volume=float((a * fl).sum() * h3),
            n_droplets=self.n_droplets,
            energy=float(self.interior(self.E).sum() * h3),
        )

    def pool_dimensions(self):
        """Length, width and depth of the liquid region (below the wire tip)."""
        h = self.cfg.h
        liq = self.liquid_mask()
        if not liq.any():
            return dict(length=0.0, width=0.0, depth=0.0)
        ii, jj, kk = np.nonzero(liq)
        width = (jj.max() - jj.min() + 1) * h
        if self.cfg.symmetry_y and not self.cfg.two_d:
            width = 2 * (jj.max() + 1) * h
        depth = max(self.k_substrate - kk.min(), 0) * h
        return dict(length=(ii.max() - ii.min() + 1) * h, width=width, depth=depth)

    def bead_metrics(self, x_range=None):
        """Bead geometry averaged over cross-sections in x_range (m).

        height: reinforcement above the original surface
        width: width of the deposit at the original surface
        penetration: depth of the fusion boundary below the original surface
        """
        cfg, h = self.cfg, self.cfg.h
        a = self.interior(self.alpha)
        Tp = self.interior(self.Tpeak)
        ks = self.k_substrate
        if x_range is None:
            x_range = (cfg.torch_x0 + 3e-3, self.torch_position()[0] - 4e-3)
        i0 = max(int(x_range[0] / h), 0)
        i1 = min(int(x_range[1] / h), self.nx - 1)
        if i1 < i0:
            i0, i1 = 0, self.nx - 1
        sym = 2.0 if (cfg.symmetry_y and not cfg.two_d) else 1.0
        H, W, P, A = [], [], [], []
        for i in range(i0, i1 + 1):
            above = a[i, :, ks:].sum(axis=1) * h           # deposit height per column
            H.append(above.max())
            W.append((above > 0.5 * h).sum() * h * sym)
            A.append(above.sum() * h * sym)
            fused = (Tp[i, :, :ks] >= 0.5 * (self.mat.T_solidus + self.mat.T_liquidus))
            if fused.any():
                kmin = np.nonzero(fused.any(axis=0))[0].min()
                P.append((ks - kmin) * h)
            else:
                P.append(0.0)
        out = dict(height=float(np.mean(H)), width=float(np.mean(W)),
                   penetration=float(np.mean(P)), area=float(np.mean(A)),
                   n_sections=i1 - i0 + 1)
        if cfg.two_d:
            out["width"] = float("nan")
        return out

    def to_vtk(self, path):
        from ..io_vtk import write_vti_legacy
        T = self.interior(self.T)
        fl = np.clip((T - self.mat.T_solidus) / (self.mat.T_liquidus - self.mat.T_solidus), 0, 1)
        a = self.interior(self.alpha)
        return write_vti_legacy(path, (0, 0, 0), self.cfg.h, {
            "alpha": a, "temperature": T, "liquid_fraction": fl * a,
            "pressure": self.interior(self.p), "peak_temperature": self.interior(self.Tpeak),
            "velocity": self.cell_velocity()})

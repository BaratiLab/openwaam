"""Part-scale transient thermal model of a WAAM build.

Finite-volume heat conduction on a voxel grid. Voxels of the part are switched
on as the torch passes ("element birth"), a Goldak double-ellipsoid source
follows the torch, and every exposed face loses heat by convection and
radiation. Enthalpy formulation, so latent heat is handled exactly.

The torch follows a ``Trajectory`` from ``openwaam.robot``, which is the link
to the robot side: if the robot slows down in a corner or waits between
layers, the thermal model sees exactly that.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from ..materials import Material
from ..process import Process
from ..physics.evaporation import evaporation_flux

SB = 5.670374e-8
NEVER = 1e30


# Heat loss under the plate (ThermalConfig.h_base, W/m2/K) for fixtures that have been compared with
# thermocouples. The default, 200, is a plate lying on a steel table. It is too high for a plate held
# off the table: on the PIONEER walls (plate on four corner clamps) it left the model 40-85 K too cold.
FIXTURE_H_BASE = {
    "on_table": dict(h_base=200.0, source="default; not compared with a measurement"),
    "water_cooled_backing": dict(h_base=300.0, source="Ding et al. 2011 wall (examples/validation_ding_wall); "
                                 "set before the thermocouple data were read; peak 364 C at 5 mm against 364 C"),
    "corner_clamps": dict(h_base=30.0, source="PIONEER M1_60, fitted together with an arc efficiency of 0.9 "
                          "(examples/validation_pioneer_timing); held out: M1_30 and M1_240, MAE 10-12 K at TC3. "
                          "Use the efficiency with it: the two were fitted as a pair"),
}


@dataclass
class ThermalConfig:
    """Grid, boundary conditions, heat source and output settings of the part-scale thermal model. SI units."""
    voxel: float = 1.0e-3                 # in-plane voxel size
    voxel_z: float | None = None          # default: layer height / round(layer height / voxel)
    substrate_thickness: float = 10e-3
    substrate_margin: float = 20e-3       # plate extends this far beyond the part in x and y
    substrate_size: tuple | None = None   # (lx, ly) overrides the margin
    T_ambient: float = 300.0
    T_substrate: float = 300.0            # preheat
    h_conv: float = 15.0                  # W/m2/K on free surfaces
    h_base: float = 200.0                 # W/m2/K under the plate (fixture contact); see FIXTURE_H_BASE
    deposit: bool = True                  # False: heat source only, no material added
    deposit_superheat: float = 100.0      # new metal arrives at liquidus + this
    # Goldak double ellipsoid; None -> derived from the bead size
    goldak_a: float | None = None         # half width
    goldak_b: float | None = None         # depth
    goldak_cf: float | None = None        # front length
    goldak_cr: float | None = None        # rear length
    goldak_ff: float = 0.6
    # Robustness options (off by default, so earlier and validated results reproduce exactly;
    # workflow.thermal_history, the route of run_part, the server and certify, switches them on):
    source_depth: float = 0.0             # Goldak centre this far below the torch tip. The tip is the top of the
                                          # bead being laid; one layer height puts the centre on the surface the arc
                                          # acts on (the plate for the first layer, the previous layer after)
    min_source_cells: float | None = None  # derived Goldak lengths (a, cf, and b vertically) are at least this many
                                          # voxels. A source narrower than about two cells dumps the arc power into a
                                          # few cells: peaks of 4000-6000 C and false "vaporisation" porosity
    dt_safety: float = 0.9
    monitor_dt: float = 0.25              # interval for probes and melt-pool size
    cooling_window: tuple = (1073.15, 773.15)   # t8/5 by default
    final_cooling: float = 60.0           # extra simulated time after the last move
    pool_conductivity_factor: float = 1.0  # multiplies the liquid conductivity: stands in for convection in the
                                          # pool, which this model does not resolve. 2-4 is common practice; the
                                          # time step shrinks by about the same factor
    T_critical: float | None = None       # solid-state temperature of concern (K) for the time-above map; default 0.67 T_solidus
    solidification_window: float = 150.0  # K below the solidus over which the solidification cooling rate is measured
    interpass_temperature: float | None = None   # hold before each layer until the start point is below this, K
    interpass_max_wait: float = 3600.0    # give up waiting after this long, s
    probes: dict = field(default_factory=dict)  # name -> (x, y, z) in part coordinates

    auto_z_refine: bool = True
    occupancy: bool = True
    evaporation: bool = True
    evap_onset: float = 0.6
    evap_recoil_beta: float = 0.18

    @classmethod
    def legacy(cls, **kwargs):
        """0.15 defaults for reproducible comparisons."""
        return cls(evaporation=False, auto_z_refine=False, occupancy=False, **kwargs)


@njit(cache=True)
def _T_of_H(H, rho, cp_s, cp_l, Ts, Tl, L):
    Hs = rho * cp_s * Ts
    if H <= Hs:
        return H / (rho * cp_s)
    cm = 0.5 * (cp_s + cp_l) + L / (Tl - Ts)
    Hl = Hs + rho * cm * (Tl - Ts)
    if H < Hl:
        return Ts + (H - Hs) / (rho * cm)
    return Tl + (H - Hl) / (rho * cp_l)


@njit(cache=True)
def _H_of_T(T, rho, cp_s, cp_l, Ts, Tl, L):
    if T <= Ts:
        return rho * cp_s * T
    cm = 0.5 * (cp_s + cp_l) + L / (Tl - Ts)
    if T < Tl:
        return rho * (cp_s * Ts + cm * (T - Ts))
    return rho * (cp_s * Ts + cm * (Tl - Ts) + cp_l * (T - Tl))


@njit(cache=True, parallel=True)
def _step(H, T, active, t_act, kcond, dH, Tpeak, t_hi, t_cool, mat, d, origin, t, dt,
          T_amb, h_conv, h_base, emis, H_dep,
          torch, tangent, Q, ga, gb, gcf, gcr, gff, T_hi, T_lo, hist, hp, ceiling, ns, evap, ledger):
    """Advance one explicit step. Returns (newly activated voxels, heat lost J,
    source heat actually delivered J)."""
    nx, ny, nz = T.shape
    rho, cp_s, cp_l, Ts, Tl, L, k_s, k_l = mat[0], mat[1], mat[2], mat[3], mat[4], mat[5], mat[6], mat[7]
    dx, dy, dz = d[0], d[1], d[2]
    onset, H_onset, boil, H_boil, Lv, M, beta, H_ambient = evap
    # Skip permanently empty space above the last possible birth in each column.
    # 1. element birth
    new_i = np.zeros(nx, dtype=np.int64)
    lost_arr = np.zeros(nx)
    for i in prange(nx):
        cnt = 0
        for j in range(ny):
            for k in range(ns, ceiling[i, j]):
                if active[i, j, k] == 0 and t_act[i, j, k] <= t:
                    active[i, j, k] = 1
                    H[i, j, k] = H_dep
                    T[i, j, k] = _T_of_H(H_dep, rho, cp_s, cp_l, Ts, Tl, L)
                    if k > 0 and active[i, j, k - 1]:
                        hist[5, i, j, k] = T[i, j, k - 1]
                    if boil > 0:
                        ledger[0, i, j, k] = max(0., H_dep - H_ambient)
                    cnt += 1
        new_i[i] = cnt
    # 2. conductivity
    for i in prange(nx):
        for j in range(ny):
            for k in range(ceiling[i, j]):
                if active[i, j, k]:
                    Tc = T[i, j, k]
                    fl = 0.0 if Tc <= Ts else (1.0 if Tc >= Tl else (Tc - Ts) / (Tl - Ts))
                    kcond[i, j, k] = k_s + fl * (k_l - k_s)
    # 3. Goldak weights (normalised on the active voxels so the power is exact)
    wsum = 0.0
    if Q > 0.0:
        i0 = max(0, int((torch[0] - 3 * max(gcf, gcr) - origin[0]) / dx))
        i1 = min(nx, int((torch[0] + 3 * max(gcf, gcr) - origin[0]) / dx) + 2)
        j0 = max(0, int((torch[1] - 3 * max(gcf, gcr) - origin[1]) / dy))
        j1 = min(ny, int((torch[1] + 3 * max(gcf, gcr) - origin[1]) / dy) + 2)
        k0 = max(0, int((torch[2] - 3 * gb - origin[2]) / dz))
        k1 = min(nz, int((torch[2] + gb - origin[2]) / dz) + 2)
        for i in range(i0, i1):
            for j in range(j0, j1):
                for k in range(k0, k1):
                    if active[i, j, k]:
                        rx = origin[0] + (i + 0.5) * dx - torch[0]
                        ry = origin[1] + (j + 0.5) * dy - torch[1]
                        rz = origin[2] + (k + 0.5) * dz - torch[2]
                        xi = rx * tangent[0] + ry * tangent[1]
                        eta = -rx * tangent[1] + ry * tangent[0]
                        if xi >= 0.0:
                            w = gff / gcf * np.exp(-3.0 * xi * xi / (gcf * gcf))
                        else:
                            w = (2.0 - gff) / gcr * np.exp(-3.0 * xi * xi / (gcr * gcr))
                        w *= np.exp(-3.0 * eta * eta / (ga * ga) - 3.0 * rz * rz / (gb * gb))
                        dH[i, j, k] = w
                        wsum += w
    else:
        i0 = i1 = j0 = j1 = k0 = k1 = 0
    qscale = Q / (wsum * dx * dy * dz) if wsum > 0.0 else 0.0
    # 4. conduction, losses, source
    idx2, idy2, idz2 = 1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz)
    for i in prange(nx):
        lost_i = 0.0
        for j in range(ny):
            for k in range(ceiling[i, j]):
                if active[i, j, k] == 0:
                    continue
                Tc = T[i, j, k]
                kc = kcond[i, j, k]
                s = 0.0
                qs = h_conv * (Tc - T_amb) + emis * SB * (Tc ** 4 - T_amb ** 4)
                if i > 0 and active[i - 1, j, k]:
                    kn = kcond[i - 1, j, k]
                    s += 2 * kc * kn / (kc + kn) * (T[i - 1, j, k] - Tc) * idx2
                else:
                    s -= qs / dx
                    lost_i += qs * dy * dz
                if i < nx - 1 and active[i + 1, j, k]:
                    kn = kcond[i + 1, j, k]
                    s += 2 * kc * kn / (kc + kn) * (T[i + 1, j, k] - Tc) * idx2
                else:
                    s -= qs / dx
                    lost_i += qs * dy * dz
                if j > 0 and active[i, j - 1, k]:
                    kn = kcond[i, j - 1, k]
                    s += 2 * kc * kn / (kc + kn) * (T[i, j - 1, k] - Tc) * idy2
                else:
                    s -= qs / dy
                    lost_i += qs * dx * dz
                if j < ny - 1 and active[i, j + 1, k]:
                    kn = kcond[i, j + 1, k]
                    s += 2 * kc * kn / (kc + kn) * (T[i, j + 1, k] - Tc) * idy2
                else:
                    s -= qs / dy
                    lost_i += qs * dx * dz
                if k > 0 and active[i, j, k - 1]:
                    kn = kcond[i, j, k - 1]
                    s += 2 * kc * kn / (kc + kn) * (T[i, j, k - 1] - Tc) * idz2
                elif k == 0:
                    qb = h_base * (Tc - T_amb)
                    s -= qb / dz
                    lost_i += qb * dx * dy
                else:
                    s -= qs / dz
                    lost_i += qs * dx * dy
                if k < nz - 1 and active[i, j, k + 1]:
                    kn = kcond[i, j, k + 1]
                    s += 2 * kc * kn / (kc + kn) * (T[i, j, k + 1] - Tc) * idz2
                else:
                    s -= qs / dz
                    lost_i += qs * dx * dy
                if i0 <= i < i1 and j0 <= j < j1 and k0 <= k < k1:
                    s += qscale * dH[i, j, k]
                H[i, j, k] += dt * s
                if boil > 0:
                    if s > 0 and k >= ns:
                        ledger[0, i, j, k] += dt * s
                    if Tc > onset:
                        # Exposed area per unit volume, excluding fixture contact.
                        area = ((2 - int(i > 0 and active[i-1,j,k] != 0)
                                   - int(i+1 < nx and active[i+1,j,k] != 0)) / dx
                              + (2 - int(j > 0 and active[i,j-1,k] != 0)
                                   - int(j+1 < ny and active[i,j+1,k] != 0)) / dy
                              + (int(k > 0 and not active[i,j,k-1])
                                 + int(k+1 == nz or not active[i,j,k+1])) / dz)
                        if area > 0:
                            q = evaporation_flux(min(Tc, boil), boil, Lv, M, beta)
                            loss = min(dt * area * q, max(0., H[i,j,k] - H_onset))
                            ledger[1,i,j,k] += loss
                            H[i,j,k] -= loss
                    if H[i,j,k] >= H_boil:
                        ledger[2,i,j,k] += H[i,j,k] - H_boil
                        ledger[3,i,j,k] += dt
                        ledger[4,i,j,k] += 1
                        H[i,j,k] = H_boil
        lost_arr[i] = lost_i
    # 5. temperature and history
    T_crit, T_arm, T_w = hp[0], hp[1], hp[2]
    tn = t + dt
    for i in prange(nx):
        for j in range(ny):
            for k in range(ceiling[i, j]):
                if active[i, j, k]:
                    To = T[i, j, k]
                    Tn = _T_of_H(H[i, j, k], rho, cp_s, cp_l, Ts, Tl, L)
                    if boil > 0 and Tn > boil:
                        Tn = boil
                    T[i, j, k] = Tn
                    if Tn > Tpeak[i, j, k]:
                        Tpeak[i, j, k] = Tn
                    if To > T_hi and Tn <= T_hi:
                        t_hi[i, j, k] = tn
                    if To > T_lo and Tn <= T_lo and t_hi[i, j, k] > 0.0:
                        t_cool[i, j, k] = tn - t_hi[i, j, k]
                        t_hi[i, j, k] = 0.0       # a later reheat that stays below T_hi must not overwrite this
                    # hist: 0 time liquid, 1 time above T_crit since last melting, 2 peak after cooling (reheat peak),
                    #       3 clock, 4 time to cool through the solidification window, 5 temperature of the metal below at birth
                    if Tn >= Tl:
                        hist[0, i, j, k] += dt
                        hist[1, i, j, k] = 0.0
                    elif Tn > T_crit:
                        hist[1, i, j, k] += dt
                    if hist[2, i, j, k] < 0.0:
                        if Tn < T_arm:
                            hist[2, i, j, k] = Tn
                    elif Tn > hist[2, i, j, k]:
                        hist[2, i, j, k] = Tn
                    if To >= Ts and Tn < Ts:
                        hist[3, i, j, k] = tn
                    if To >= Ts - T_w and Tn < Ts - T_w and hist[3, i, j, k] > 0.0:
                        hist[4, i, j, k] = tn - hist[3, i, j, k]
                        hist[3, i, j, k] = 0.0
    return new_i.sum(), lost_arr.sum() * dt, (Q * dt if wsum > 0.0 else 0.0)


class ThermalModel:
    """Transient temperature field of a build on a voxel grid.

    The torch follows a ``Trajectory``. Call ``run()``, then read
    ``summary()``, ``history``, ``probe_T`` and ``interpass``, or write the
    fields with ``to_vtk(path)``.
    """
    def __init__(self, material: Material, process: Process, trajectory, bead_width: float,
                 layer_height: float, cfg: ThermalConfig | None = None):
        self.mat, self.proc, self.traj = material, process, trajectory
        self.cfg = cfg = cfg or ThermalConfig()
        self.bead_width, self.layer_height = bead_width, layer_height
        dx = dy = cfg.voxel
        dz = cfg.voxel_z or layer_height / max(1, round(layer_height / cfg.voxel))
        self.warnings = []
        if cfg.auto_z_refine and cfg.deposit and cfg.voxel_z is None and dz > layer_height / 2:
            old = dz
            dz = layer_height / 2
            work = old / dz * (2 / dx**2 + 1 / dz**2) / (2 / dx**2 + 1 / old**2)
            self.warnings.append(f"Vertical refinement to {dz*1e3:g} mm, about {work:.1f}x cell updates. "
                                 "Set voxel_z explicitly to fix the spacing.")
        self.d = np.array([dx, dy, dz])

        arc = trajectory.arc[:-1]
        pw = trajectory.pos[:-1][arc] if arc.any() else trajectory.pos
        pw = np.vstack([pw, trajectory.pos[1:][arc]]) if arc.any() else pw
        lo, hi = pw.min(axis=0), pw.max(axis=0)
        if cfg.substrate_size is not None:
            c = 0.5 * (lo[:2] + hi[:2])
            x0, y0 = c - 0.5 * np.asarray(cfg.substrate_size)
            x1, y1 = c + 0.5 * np.asarray(cfg.substrate_size)
        else:
            m = cfg.substrate_margin + 0.5 * bead_width
            x0, y0 = lo[:2] - m
            x1, y1 = hi[:2] + m
        ztop = hi[2] if cfg.deposit else 0.0
        self.nsub = max(1, int(round(cfg.substrate_thickness / dz)))
        self.origin = np.array([x0, y0, -self.nsub * dz])
        self.nx = int(np.ceil((x1 - x0) / dx))
        self.ny = int(np.ceil((y1 - y0) / dy))
        self.nz = self.nsub + (int(np.ceil(ztop / dz - 1e-9)) if cfg.deposit else 0)
        shp = (self.nx, self.ny, self.nz)

        self.T = np.full(shp, cfg.T_ambient)
        self.T[:, :, : self.nsub] = cfg.T_substrate
        self.active = np.zeros(shp, dtype=np.uint8)
        self.active[:, :, : self.nsub] = 1
        self.t_act = np.full(shp, NEVER)
        self.t_act[:, :, : self.nsub] = -NEVER
        self.layer_of = np.full(shp, -1, dtype=np.int32)
        self._dir = np.zeros(shp + (2,), dtype=np.float32)      # in-plane direction of the bead that laid each voxel
        self._distance = np.full(shp, np.inf, dtype=np.float32) if cfg.occupancy else None
        if cfg.deposit:
            self._activation_schedule()
            if cfg.occupancy and bead_width < 4 * dx:
                self.warnings.append(f"Lack of fusion not resolved for single tracks. "
                                     f"Use voxel <= {1e3 * bead_width / 4:.3g} mm.")
        if cfg.pool_conductivity_factor != 1.0:
            material = material.with_(k_liquid=material.k_liquid * cfg.pool_conductivity_factor)
            self.mat = material
        m = self.m = material.thermal_array()
        self._Hfun = lambda T: _H_of_T(float(T), *m[:6])
        self.H = np.zeros(shp)
        self.H[:, :, : self.nsub] = self._Hfun(cfg.T_substrate)
        self.Tpeak = self.T.copy()
        self.t_hi = np.zeros(shp)
        self.t_cool = np.zeros(shp)
        self._k = np.zeros(shp)
        self.hist = np.zeros((6,) + shp, dtype=np.float32)
        self.hist[2] = -1.0                       # reheat peak: not armed until the metal has cooled
        self.hist[2][:, :, : self.nsub] = cfg.T_substrate
        self.T_critical = cfg.T_critical or 0.67 * material.T_solidus
        self._hp = np.array([self.T_critical, 0.75 * material.T_solidus, cfg.solidification_window, 0.0, 0.0])
        self._ceiling = self.nz - np.argmax((self.t_act < NEVER)[:, :, ::-1], axis=2)
        if not (0 < cfg.evap_onset < 1 and 0 <= cfg.evap_recoil_beta <= 1):
            raise ValueError("evap_onset must be in (0,1), evap_recoil_beta in [0,1]")
        Tb = material.T_boil
        onset = cfg.evap_onset * Tb
        self._evap = np.array([onset, self._Hfun(onset), Tb if cfg.evaporation else 0.,
                               self._Hfun(Tb), material.latent_vapor, material.molar_mass,
                               cfg.evap_recoil_beta, self._Hfun(cfg.T_ambient)])
        self._ledger = np.zeros((5,) + (shp if cfg.evaporation else (1,1,1)))
        self.energy_evaporated_J = self.energy_capped_J = 0.
        self._dH = np.zeros(shp)
        self.T_dep = material.T_liquidus + cfg.deposit_superheat
        self.H_dep = self._Hfun(self.T_dep)
        self._dh_dep = (self.H_dep - self._Hfun(cfg.T_ambient)) * float(np.prod(self.d))

        m_cells = cfg.min_source_cells or 0.0
        a = cfg.goldak_a or max(0.6 * bead_width, m_cells * dx)
        b = cfg.goldak_b or max(1.5 * layer_height, 2 * dz, m_cells * dz)
        cf = cfg.goldak_cf or max(a, m_cells * dx)
        self.goldak = dict(a=a, b=b, cf=cf, cr=cfg.goldak_cr or 2.5 * a, ff=cfg.goldak_ff)
        if min(a, cf) < 1.75 * dx:
            self.warnings.append(
                f"heat source under-resolved: Goldak half width {1e3 * a:.2f} mm on {1e3 * dx:.2f} mm voxels. The arc power lands "
                "in a few cells, so peak temperatures (and porosity from vaporisation) are overestimated. Use a finer voxel, "
                "a wider source (goldak_a) or min_source_cells=1.75.")
        if bead_width < 4 * dx and material.k_solid > 100:
            self.warnings.append("High conductivity wall below four voxels across. Lateral conduction is under-resolved and peaks may be high.")
        if dx > bead_width:
            self.warnings.append(
                f"voxel ({1e3 * dx:.2f} mm) wider than the track spacing ({1e3 * bead_width:.2f} mm): fusion between tracks is "
                "not resolved, so the lack-of-fusion map is unreliable (a steel disc showed 16 % at 3 mm, 1-6 % at 1-1.5 mm).")
        dep_rate = process.bead_area * process.travel_speed * (self.H_dep - self._Hfun(cfg.T_ambient))
        if process.power > 0 and dep_rate > 0.9 * process.power:
            self.warnings.append(
                f"the deposited metal carries {dep_rate:.0f} W at {self.T_dep - 273.15:.0f} C, against {process.power:.0f} W of net arc "
                "power: lower deposit_superheat or check the process (wire feed, travel speed, efficiency).")
        alpha_max = max(material.k_solid / (material.rho * material.cp_solid),
                        material.k_liquid / (material.rho * material.cp_liquid))
        self.dt = cfg.dt_safety * 0.5 / (alpha_max * (1 / dx ** 2 + 1 / dy ** 2 + 1 / dz ** 2))
        self.t = 0.0
        self._debt = 0.0
        self.energy_in = 0.0
        self.energy_lost = 0.0
        self.history = dict(t=[], Tmax=[], pool_length=[], pool_width=[], pool_depth=[],
                            pool_volume=[], n_active=[], torch=[])
        self.probe_idx = {n: self._index(p) for n, p in cfg.probes.items()}
        self.probe_T = {n: [] for n in cfg.probes}
        self.interpass = {}
        self._layer_starts = trajectory.layer_start_times()
        self.t_shift = 0.0          # total interpass waiting so far: trajectory time = t - t_shift
        self.waits = {}             # layer -> seconds waited for the interpass temperature

    # ------------------------------------------------------------ geometry
    def _index(self, p):
        i = np.floor((np.asarray(p, dtype=float) - self.origin) / self.d).astype(int)
        return tuple(np.clip(i, 0, np.array(self.T.shape) - 1))

    def centres(self, axis):
        n = self.T.shape[axis]
        return self.origin[axis] + (np.arange(n) + 0.5) * self.d[axis]

    def _activation_schedule(self):
        """Voxel birth times: a voxel is born when the torch passes the nearest
        point of a bead whose w x layer_height cross-section contains it."""
        tr = self.traj
        dx, dy, dz = self.d
        hw = 0.5 * self.bead_width
        xs, ys = self.centres(0), self.centres(1)
        for n in np.nonzero(tr.arc[:-1])[0]:
            a, b = tr.pos[n], tr.pos[n + 1]
            ta, tb = tr.t[n], tr.t[n + 1]
            i0 = max(0, int((min(a[0], b[0]) - hw - self.origin[0]) / dx))
            i1 = min(self.nx, int((max(a[0], b[0]) + hw - self.origin[0]) / dx) + 1)
            j0 = max(0, int((min(a[1], b[1]) - hw - self.origin[1]) / dy))
            j1 = min(self.ny, int((max(a[1], b[1]) + hw - self.origin[1]) / dy) + 1)
            zt = max(a[2], b[2])
            k1 = min(self.nz, int(round((zt - self.origin[2]) / dz)))
            k0 = max(self.nsub, int(round((zt - self.layer_height - self.origin[2]) / dz)))
            if i1 <= i0 or j1 <= j0 or k1 <= k0:
                continue
            X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
            ab = b[:2] - a[:2]
            L2 = ab @ ab
            s = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / L2, 0, 1) if L2 > 0 else np.zeros_like(X)
            dist = np.hypot(X - (a[0] + s * ab[0]), Y - (a[1] + s * ab[1]))
            if self._distance is not None:
                near = self._distance[i0:i1, j0:j1, k0:k1]
                np.minimum(near, dist[:, :, None], out=near)
            tt = np.where(dist <= hw, ta + s * (tb - ta), NEVER)
            blk = self.t_act[i0:i1, j0:j1, k0:k1]
            new = tt[:, :, None] < blk
            blk[new] = np.broadcast_to(tt[:, :, None], blk.shape)[new]
            self.layer_of[i0:i1, j0:j1, k0:k1][new] = tr.layer[n]
            if L2 > 0:
                self._dir[i0:i1, j0:j1, k0:k1][new] = ab / np.sqrt(L2)

    # ------------------------------------------------------------- running
    def _torch_state(self, t):
        tr = self.traj
        i = int(np.clip(np.searchsorted(tr.t, t, side="right") - 1, 0, len(tr.t) - 2))
        on = bool(tr.arc[i]) and t < tr.t[-1]
        p = tr.position(t)
        dvec = tr.pos[i + 1] - tr.pos[i]
        n = np.hypot(dvec[0], dvec[1])
        tang = dvec[:2] / n if n > 1e-12 else np.array([1.0, 0.0])
        scale = 1.0 if tr.power is None else float(tr.power[i])
        if self.cfg.source_depth:
            p = np.array(p, dtype=float)
            p[2] -= self.cfg.source_depth
        return p, tang, on, scale

    def run(self, t_end=None, verbose=True, snapshot_times=(), snapshot_cb=None):
        """Run to t_end (default: end of the trajectory plus final_cooling).

        With cfg.interpass_temperature set, the torch waits before every
        layer until the point where the arc will strike has cooled to that
        temperature. Waiting stretches the build: ``t`` is wall-clock time,
        ``t - t_shift`` is time along the trajectory, ``waits`` holds the
        wait per layer.
        """
        cfg, g = self.cfg, self.goldak
        fixed_end = t_end is not None
        next_mon = self.t
        snaps = sorted(snapshot_times)
        pending_layers = sorted((t, k) for k, t in self._layer_starts.items()
                                if t >= self.t - self.t_shift)
        limit = cfg.interpass_temperature
        zero = np.zeros(2)
        while True:
            t_stop = t_end if fixed_end else self.traj.duration + cfg.final_cooling + self.t_shift
            if self.t >= t_stop - 1e-12:
                break
            dt = min(self.dt, t_stop - self.t)
            tt = self.t - self.t_shift
            p, tang, on, pscale = self._torch_state(tt)
            hold = False
            # interpass temperature: surface under the arc start point, just before the layer starts
            while pending_layers and pending_layers[0][0] <= tt + dt:
                tl, k = pending_layers[0]
                ps = self.traj.position(tl)
                idx = self._index([ps[0], ps[1], ps[2] - self.layer_height - 0.5 * self.d[2]])
                Tk = float(self.T[idx]) if self.active[idx] else None
                if (limit is not None and Tk is not None and Tk > limit
                        and self.waits.get(k, 0.0) < cfg.interpass_max_wait):
                    hold = True
                    break
                pending_layers.pop(0)
                if Tk is not None:
                    self.interpass[k] = Tk
            if hold:
                # cool with the arc off; metal not yet deposited is born later by the same amount
                unborn = (self.active == 0) & (self.t_act < 0.5 * NEVER)
                self.t_act[unborn] += dt
                self.t_shift += dt
                self.waits[k] = self.waits.get(k, 0.0) + dt
                on = False
            # Energy bookkeeping: the arc delivers power * dt. Part of it is the
            # enthalpy of the metal born this step (hot voxels appear with it
            # already inside); the Goldak source carries the remainder.
            Q = pay = 0.0
            if on:
                want = self.proc.power * pscale * dt
                pay = min(self._debt, want)
                self._debt -= pay
                Q = (want - pay) / dt
            n_new, lost, delivered = _step(self.H, self.T, self.active, self.t_act, self._k, self._dH,
                                self.Tpeak, self.t_hi, self.t_cool, self.m, self.d, self.origin,
                                self.t, dt, cfg.T_ambient, cfg.h_conv, cfg.h_base,
                                self.mat.emissivity, self.H_dep, p, tang, Q, g["a"], g["b"],
                                g["cf"], g["cr"], g["ff"], cfg.cooling_window[0],
                                cfg.cooling_window[1], self.hist, self._hp, self._ceiling,
                                self.nsub, self._evap, self._ledger)
            self._debt += n_new * self._dh_dep
            self.energy_in += pay + delivered
            self.energy_lost += lost
            self.t += dt
            if self.t >= next_mon:
                self._monitor(p)
                next_mon += cfg.monitor_dt
                if verbose and len(self.history["t"]) % max(1, int(10 / cfg.monitor_dt)) == 0:
                    h = self.history
                    print(f"t={self.t:8.1f}/{t_stop:.0f} s  Tmax={h['Tmax'][-1]:6.0f} K  "
                          f"pool L/W/D = {h['pool_length'][-1]*1e3:5.1f}/{h['pool_width'][-1]*1e3:4.1f}/"
                          f"{h['pool_depth'][-1]*1e3:4.1f} mm  active={h['n_active'][-1]}", flush=True)
            while snaps and self.t >= snaps[0]:
                ts = snaps.pop(0)
                if snapshot_cb is not None:
                    snapshot_cb(self, ts)
        # Cumulative across repeated run() calls. Keep the original reduction
        # order for convection and radiation in legacy mode.
        if cfg.evaporation:
            self.energy_lost -= self.energy_evaporated_J + self.energy_capped_J
            self.energy_evaporated_J, self.energy_capped_J = self._ledger[1:3].sum(axis=(1,2,3)) * np.prod(self.d)
            self.energy_lost += self.energy_evaporated_J + self.energy_capped_J
        self._check_after_run()
        return self

    def _check_after_run(self):
        """Warn, without stopping, about results that are more likely numerical than physical."""
        part = self.active.astype(bool)
        part[:, :, : self.nsub] = False
        n = int(part.sum())
        if n == 0:
            return
        hot = int((self.Tpeak[part] >= self.mat.T_boil).sum())
        if self.cfg.evaporation:
            self.warnings = [w for w in self.warnings if not w.startswith("Evaporation")]
            if self.energy_evaporated_J + self.energy_capped_J > .02 * self.energy_in:
                self.warnings.append("Evaporation and cap exceed 2% of net arc energy. The source may be "
                                     "under-resolved. Use finer voxels or raise min_source_cells.")
        elif hot:
            msg = (f"{hot} part voxels ({100 * hot / n:.2f} %) reached the boiling point "
                   f"(peak {float(self.Tpeak[part].max()) - 273.15:.0f} C).")
            if hot / n > 0.005:
                msg += (" Over 0.5 % of the part: most likely a numerical artefact of an under-resolved heat source, not "
                        "real vaporisation; treat the porosity map with care.")
            self.warnings = [w for w in self.warnings if "reached the boiling point" not in w] + [msg]
        starved = [k for k, w in self.waits.items() if w >= self.cfg.interpass_max_wait - 1e-6]
        self.warnings = [w for w in self.warnings if not w.startswith("interpass temperature not reached")]
        if starved:
            self.warnings.append(f"interpass temperature not reached within {self.cfg.interpass_max_wait:.0f} s before "
                                 f"{len(starved)} layer(s) (first: {min(starved)}); the build went on hotter than the limit.")

    def _monitor(self, torch):
        h = self.history
        act = self.active.astype(bool)
        Ta = np.where(act, self.T, 0.0)
        h["t"].append(self.t)
        h["Tmax"].append(float(Ta.max()))
        h["n_active"].append(int(act.sum()))
        h["torch"].append(np.array(torch))
        liq = Ta > self.mat.T_liquidus
        if liq.any():
            ii, jj, kk = np.nonzero(liq)
            ex = np.array([np.ptp(ii) + 1, np.ptp(jj) + 1, np.ptp(kk) + 1]) * self.d
            h["pool_length"].append(float(max(ex[0], ex[1])))
            h["pool_width"].append(float(min(ex[0], ex[1])))
            h["pool_depth"].append(float(ex[2]))
            h["pool_volume"].append(float(liq.sum() * np.prod(self.d)))
        else:
            for kname in ("pool_length", "pool_width", "pool_depth", "pool_volume"):
                h[kname].append(0.0)
        for n, idx in self.probe_idx.items():
            self.probe_T[n].append(float(self.T[idx]) if self.active[idx] else np.nan)

    # -------------------------------------------------------------- output
    def stored_energy(self):
        """Enthalpy in the active voxels relative to everything at ambient, J."""
        act = self.active.astype(bool)
        return float((self.H[act] - self._Hfun(self.cfg.T_ambient)).sum() * np.prod(self.d))

    def summary(self):
        h = self.history
        on = np.array(h["pool_volume"]) > 0
        mean = lambda k: float(np.mean(np.array(h[k])[on])) if on.any() else 0.0
        part = self.active.astype(bool)
        part[:, :, : self.nsub] = False
        tc = self.t_cool[part]
        tc = tc[tc > 0]
        return dict(
            grid=(self.nx, self.ny, self.nz), voxel=self.d.tolist(), dt=self.dt,
            simulated_time=self.t, deposited_volume=float(part.sum() * np.prod(self.d)),
            peak_temperature=float(self.Tpeak[self.active.astype(bool)].max()),
            mean_pool_length=mean("pool_length"), mean_pool_width=mean("pool_width"),
            mean_pool_depth=mean("pool_depth"),
            interpass_temperature={int(k): v for k, v in sorted(self.interpass.items())},
            interpass_wait={int(k): v for k, v in sorted(self.waits.items())},
            total_interpass_wait=self.t_shift,
            cooling_time_median=float(np.median(tc)) if tc.size else float("nan"),
            cooling_window=list(self.cfg.cooling_window),
            energy_evaporated_J=float(self.energy_evaporated_J), energy_capped_J=float(self.energy_capped_J),
            energy_in=self.energy_in, energy_lost=self.energy_lost,
            final_max_temperature=float(np.where(self.active.astype(bool), self.T, 0).max()),
            cells_above_boiling=int((self.Tpeak[part] >= self.mat.T_boil).sum()),
        )

    def _occupancy(self, born):
        """4 by 4 midpoint quadrature in the transverse and vertical directions."""
        from ..robot.bead import BeadModel
        dx, _, dz = self.d
        bead = BeadModel(self.bead_width, self.layer_height)
        phi = np.zeros_like(born, dtype=np.float32)
        y = self._distance[:, :, self.nsub:][born]
        z = self.centres(2)[self.nsub:][np.nonzero(born)[2]]
        offsets = (np.arange(4) + .5) / 4
        fill = np.zeros_like(y)
        for u in offsets:
            height = bead.profile(y + dx * (u - .5))
            for v in offsets:
                fill += ((z + dz * (v - .5)) % self.layer_height < height)
        phi[born] = fill / 16
        return phi

    def fields(self):
        """Thermal-history maps on the voxels of the part (plate excluded), as a dict of arrays.

        born, layer, peak_temperature, time_liquid (time at or above the liquidus;
        thin edges can quench through it within one step and show zero),
        time_above_critical (since the
        last melting), reheat_peak (highest temperature after first cooling: tells
        whether the metal was remelted by its neighbours), solidification_time
        (time to cool from the solidus to solidus - window), cooling_rate (K/s over
        that window), landing_temperature (temperature of the metal below at the
        instant this voxel was deposited; it includes preheating by the approaching
        arc), t_act (time of deposition).
        """
        ns = self.nsub
        part = self.active[:, :, ns:].astype(bool)
        h = self.hist[:, :, :, ns:]
        w = self.cfg.solidification_window
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(h[4] > 0, w / h[4], np.nan)
        extra = {}
        if self.cfg.occupancy:
            extra.update(phi=self._occupancy(part), bead_width=self.bead_width,
                         bead_direction=self._dir[:, :, ns:].copy())
        if self.cfg.evaporation:
            heat, flux, cap, duration, steps = self._ledger[:, :, :, ns:]
            extra.update(time_at_cap=duration.copy(), cap_steps=steps.copy(),
                         evaporation_fraction=(flux + cap) / np.maximum(heat, 1.e-30))
        return dict(**extra, born=part, layer=self.layer_of[:, :, ns:], peak_temperature=np.where(part, self.Tpeak[:, :, ns:], np.nan),
                    time_liquid=h[0].copy(), time_above_critical=h[1].copy(), reheat_peak=h[2].copy(),
                    solidification_time=h[4].copy(), cooling_rate=rate, landing_temperature=h[5].copy(),
                    t_act=self.t_act[:, :, ns:].copy(), plate_reheat_peak=self.hist[2][:, :, ns - 1].copy(),
                    x=self.centres(0), y=self.centres(1), z=self.centres(2)[ns:], d=self.d.copy(),
                    T_critical=self.T_critical, T_solidus=self.mat.T_solidus, T_liquidus=self.mat.T_liquidus,
                    T_boil=self.mat.T_boil)

    def bead_direction(self):
        """Unit vector (nx, ny, nz, 3) along the bead that laid each voxel; zero in the plate
        and where nothing was deposited. In the plate under the part it is the direction of the
        first bead above, which is what the distortion model needs for the plate's plastic strain."""
        d = np.zeros(self.t_act.shape + (3,))
        d[..., :2] = self._dir
        ns = self.nsub
        first = d[:, :, ns, :]                                  # first deposited layer
        # carry it down into the plate, and sideways to plate voxels beside the part
        col = first.copy()
        if col.any():
            from scipy import ndimage
            has = np.abs(col).sum(axis=-1) > 0
            idx = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
            col = col[idx[0], idx[1]]
        d[:, :, :ns, :] = col[:, :, None, :]
        return d

    def to_vtk(self, path):
        from ..io_vtk import write_vti_legacy
        act = self.active.astype(bool)
        return write_vti_legacy(path, self.origin, self.d, {
            "active": act.astype(float), "temperature": np.where(act, self.T, self.cfg.T_ambient),
            "peak_temperature": self.Tpeak, "cooling_time": self.t_cool,
            "layer": self.layer_of.astype(float)})

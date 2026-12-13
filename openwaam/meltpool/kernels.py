"""Compiled numerical kernels for the melt-pool solver.

Grid convention
---------------
Uniform cubic cells of size h. Every array has shape (nx+2, ny+2, nz+2):
index 0 and n+1 are ghost layers, 1..n is the interior.

Staggered (MAC) velocities: u[i, j, k] lives on the low-x face of cell
(i, j, k), so faces i = 1 and i = nx+1 are the domain walls. v and w follow
the same rule in y and z. The top boundary (k = nz+1) is open at p = 0.

mat = [rho, cp_s, cp_l, T_sol, T_liq, L, k_s, k_l]
"""
import numpy as np
from numba import njit, prange

from ..physics.evaporation import evaporation_flux

LN2 = 0.6931471805599453


# --------------------------------------------------------------------------
# thermodynamics
# --------------------------------------------------------------------------
@njit(cache=True)
def h_metal(T, mat):
    cp_s, cp_l, Ts, Tl, L = mat[1], mat[2], mat[3], mat[4], mat[5]
    if T <= Ts:
        return cp_s * T
    cm = 0.5 * (cp_s + cp_l) + L / (Tl - Ts)
    if T < Tl:
        return cp_s * Ts + cm * (T - Ts)
    return cp_s * Ts + cm * (Tl - Ts) + cp_l * (T - Tl)


@njit(cache=True)
def liquid_fraction(T, mat):
    Ts, Tl = mat[3], mat[4]
    if T <= Ts:
        return 0.0
    if T >= Tl:
        return 1.0
    return (T - Ts) / (Tl - Ts)


@njit(cache=True)
def mix_energy(a, T, mat, rho_g, cp_g):
    """Volumetric enthalpy of a cell holding metal fraction a at temperature T."""
    return a * mat[0] * h_metal(T, mat) + (1.0 - a) * rho_g * cp_g * T


@njit(cache=True)
def mix_temperature(E, a, mat, rho_g, cp_g):
    """Invert mix_energy for T (piecewise linear, exact)."""
    rho, cp_s, cp_l, Ts, Tl, L = mat[0], mat[1], mat[2], mat[3], mat[4], mat[5]
    g = (1.0 - a) * rho_g * cp_g
    Es = a * rho * cp_s * Ts + g * Ts
    if E <= Es:
        return E / (a * rho * cp_s + g)
    cm = 0.5 * (cp_s + cp_l) + L / (Tl - Ts)
    El = Es + (a * rho * cm + g) * (Tl - Ts)
    if E < El:
        return Ts + (E - Es) / (a * rho * cm + g)
    return Tl + (E - El) / (a * rho * cp_l + g)


@njit(cache=True)
def energy_field(alpha, T, mat, rho_g, cp_g, E):
    nx, ny, nz = alpha.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                E[i, j, k] = mix_energy(alpha[i, j, k], T[i, j, k], mat, rho_g, cp_g)


@njit(cache=True)
def temperature_field(E, alpha, mat, rho_g, cp_g, T, Tmin, Tmax):
    nx, ny, nz = alpha.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                t = mix_temperature(E[i, j, k], alpha[i, j, k], mat, rho_g, cp_g)
                if t < Tmin:
                    t = Tmin
                    E[i, j, k] = mix_energy(alpha[i, j, k], t, mat, rho_g, cp_g)
                elif t > Tmax:
                    t = Tmax
                    E[i, j, k] = mix_energy(alpha[i, j, k], t, mat, rho_g, cp_g)
                T[i, j, k] = t


# --------------------------------------------------------------------------
# interface geometry
# --------------------------------------------------------------------------
@njit(cache=True)
def smooth(alpha, out, tmp, passes):
    """Separable 1-2-1 filter applied `passes` times (ghosts must be filled)."""
    nx, ny, nz = alpha.shape
    out[:] = alpha
    for _ in range(passes):
        tmp[:] = out
        for i in range(1, nx - 1):
            for j in range(ny):
                for k in range(nz):
                    out[i, j, k] = 0.25 * (tmp[i - 1, j, k] + tmp[i + 1, j, k]) + 0.5 * tmp[i, j, k]
        tmp[:] = out
        for i in range(nx):
            for j in range(1, ny - 1):
                for k in range(nz):
                    out[i, j, k] = 0.25 * (tmp[i, j - 1, k] + tmp[i, j + 1, k]) + 0.5 * tmp[i, j, k]
        tmp[:] = out
        for i in range(nx):
            for j in range(ny):
                for k in range(1, nz - 1):
                    out[i, j, k] = 0.25 * (tmp[i, j, k - 1] + tmp[i, j, k + 1]) + 0.5 * tmp[i, j, k]
        # re-fill ghosts (zero gradient)
        out[0, :, :] = out[1, :, :]
        out[nx - 1, :, :] = out[nx - 2, :, :]
        out[:, 0, :] = out[:, 1, :]
        out[:, ny - 1, :] = out[:, ny - 2, :]
        out[:, :, 0] = out[:, :, 1]
        out[:, :, nz - 1] = out[:, :, nz - 2]


@njit(cache=True)
def normals_curvature(als, h, n1, n2, n3, gmag, kappa):
    """Unit normal (pointing into the metal), |grad alpha| and curvature from
    the smoothed volume fraction. kappa > 0 for a convex metal body."""
    nx, ny, nz = als.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                gx = (als[i + 1, j, k] - als[i - 1, j, k]) / (2 * h)
                gy = (als[i, j + 1, k] - als[i, j - 1, k]) / (2 * h)
                gz = (als[i, j, k + 1] - als[i, j, k - 1]) / (2 * h)
                g = np.sqrt(gx * gx + gy * gy + gz * gz)
                gmag[i, j, k] = g
                if g * h > 1e-6:
                    n1[i, j, k] = gx / g
                    n2[i, j, k] = gy / g
                    n3[i, j, k] = gz / g
                else:
                    n1[i, j, k] = 0.0
                    n2[i, j, k] = 0.0
                    n3[i, j, k] = 0.0
    for arr in (n1, n2, n3, gmag):
        arr[0, :, :] = arr[1, :, :]
        arr[nx - 1, :, :] = arr[nx - 2, :, :]
        arr[:, 0, :] = arr[:, 1, :]
        arr[:, ny - 1, :] = arr[:, ny - 2, :]
        arr[:, :, 0] = arr[:, :, 1]
        arr[:, :, nz - 1] = arr[:, :, nz - 2]
    # zero normal component through walls keeps a 90 degree contact angle
    n1[0, :, :] = -n1[1, :, :]
    n1[nx - 1, :, :] = -n1[nx - 2, :, :]
    n2[:, 0, :] = -n2[:, 1, :]
    n2[:, ny - 1, :] = -n2[:, ny - 2, :]
    n3[:, :, 0] = -n3[:, :, 1]
    kmax = 1.0 / h
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if gmag[i, j, k] * h > 1e-3:
                    d = ((n1[i + 1, j, k] - n1[i - 1, j, k])
                         + (n2[i, j + 1, k] - n2[i, j - 1, k])
                         + (n3[i, j, k + 1] - n3[i, j, k - 1])) / (2 * h)
                    kv = -d
                    if kv > kmax:
                        kv = kmax
                    elif kv < -kmax:
                        kv = -kmax
                    kappa[i, j, k] = kv
                else:
                    kappa[i, j, k] = 0.0


@njit(cache=True)
def _tang(phi, known, i, j, k, d, mark):
    """Magnitude of the difference of phi across cell (i, j, k) in the two directions
    perpendicular to axis d, per cell, using only cells that already hold a value."""
    nx, ny, nz = phi.shape
    g2 = 0.0
    for e in range(3):
        if e == d:
            continue
        ia, ja, ka, ib, jb, kb = i, j, k, i, j, k
        if e == 0:
            ia, ib = i - 1, i + 1
        elif e == 1:
            ja, jb = j - 1, j + 1
        else:
            ka, kb = k - 1, k + 1
        oka = ia >= 0 and ja >= 0 and ka >= 0 and 0.0 < known[ia, ja, ka] < mark
        okb = ib < nx and jb < ny and kb < nz and 0.0 < known[ib, jb, kb] < mark
        if oka and okb:
            g = 0.5 * (phi[ib, jb, kb] - phi[ia, ja, ka])
        elif okb:
            g = phi[ib, jb, kb] - phi[i, j, k]
        elif oka:
            g = phi[i, j, k] - phi[ia, ja, ka]
        else:
            g = 0.0
        g2 += g * g
    return np.sqrt(g2)


@njit(cache=True)
def extend_into_solid(alpha, T, T_mid, phi, known, passes, cot=0.0):
    """Liquid/gas indicator with the solid treated as a wall.

    phi = alpha in fluid cells. In solid cells (frozen metal) phi is carried
    outward from the neighbouring fluid, layer by layer. Copied unchanged
    (cot = 0) this is a zero normal-gradient condition: the liquid surface
    meets the solid at 90 degrees. With cot = cot(theta) the copied value is
    shifted along the wall by one cell times cot(theta), phi + cot * |d phi
    along the wall|, which continues the surface into the solid as a plane
    at the contact angle theta (measured through the liquid): theta < 90
    wets, theta > 90 does not."""
    nx, ny, nz = alpha.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                solid = T[i, j, k] < T_mid and alpha[i, j, k] > 0.05
                known[i, j, k] = 0.0 if solid else 1.0
                phi[i, j, k] = alpha[i, j, k]
    for p in range(passes):
        mark = 2.0 + p
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if known[i, j, k] != 0.0:
                        continue
                    sm = 0.0
                    cnt = 0
                    for q in range(6):
                        d = q // 2
                        s = 1 - 2 * (q % 2)
                        ii, jj, kk = i, j, k
                        if d == 0:
                            ii = i + s
                        elif d == 1:
                            jj = j + s
                        else:
                            kk = k + s
                        if ii < 0 or jj < 0 or kk < 0 or ii >= nx or jj >= ny or kk >= nz:
                            continue
                        if 0.0 < known[ii, jj, kk] < mark:
                            v = phi[ii, jj, kk]
                            if cot != 0.0:
                                v += cot * _tang(phi, known, ii, jj, kk, d, mark)
                                if v < 0.0:
                                    v = 0.0
                                elif v > 1.0:
                                    v = 1.0
                            sm += v
                            cnt += 1
                    if cnt > 0:
                        phi[i, j, k] = sm / cnt
                        known[i, j, k] = mark


@njit(cache=True)
def _cl(i, n):
    return 0 if i < 0 else (n - 1 if i >= n else i)


@njit(cache=True)
def height_function_curvature(alpha, n1, n2, n3, h, khf):
    """Curvature from height functions (3x3 columns of 7 cells along the
    dominant normal direction). Cells where the stencil is not a clean
    graph get the sentinel 1e30 and fall back to the smoothed estimate."""
    nx, ny, nz = alpha.shape
    BAD = 1e30
    H = np.zeros((3, 3))
    kmax = 1.0 / h
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = alpha[i, j, k]
                khf[i, j, k] = BAD
                if a < 1e-3 or a > 1.0 - 1e-3:
                    continue
                ax, ay, az = abs(n1[i, j, k]), abs(n2[i, j, k]), abs(n3[i, j, k])
                if ax + ay + az == 0.0:
                    continue
                d = 2
                if ax >= ay and ax >= az:
                    d = 0
                elif ay >= az:
                    d = 1
                ok = True
                for p in range(-1, 2):
                    for q in range(-1, 2):
                        sm = 0.0
                        for m in range(-3, 4):
                            if d == 0:
                                sm += alpha[_cl(i + m, nx), _cl(j + p, ny), _cl(k + q, nz)]
                            elif d == 1:
                                sm += alpha[_cl(i + p, nx), _cl(j + m, ny), _cl(k + q, nz)]
                            else:
                                sm += alpha[_cl(i + p, nx), _cl(j + q, ny), _cl(k + m, nz)]
                        H[p + 1, q + 1] = sm
                        if sm < 0.5 or sm > 6.5:
                            ok = False
                if not ok:
                    continue
                Hp = 0.5 * (H[2, 1] - H[0, 1])
                Hq = 0.5 * (H[1, 2] - H[1, 0])
                Hpp = H[2, 1] - 2.0 * H[1, 1] + H[0, 1]
                Hqq = H[1, 2] - 2.0 * H[1, 1] + H[1, 0]
                Hpq = 0.25 * (H[2, 2] - H[2, 0] - H[0, 2] + H[0, 0])
                kv = -(Hpp * (1.0 + Hq * Hq) + Hqq * (1.0 + Hp * Hp) - 2.0 * Hpq * Hp * Hq) / (
                    (1.0 + Hp * Hp + Hq * Hq) ** 1.5 * h)
                if kv > kmax:
                    kv = kmax
                elif kv < -kmax:
                    kv = -kmax
                khf[i, j, k] = kv


@njit(cache=True)
def surface_index(alpha, ks):
    """For every column, index of the top cell of the metal that is connected
    to the bottom of the domain (0 if the column holds no metal)."""
    nx, ny, nz = alpha.shape
    for i in range(nx):
        for j in range(ny):
            top = 0
            for k in range(1, nz - 1):
                if alpha[i, j, k] > 0.5:
                    top = k
                else:
                    break
            ks[i, j] = top


# --------------------------------------------------------------------------
# VOF + enthalpy advection (direction-split THINC/WLIC)
# --------------------------------------------------------------------------
@njit(cache=True)
def _lcosh(x):
    ax = abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LN2


@njit(cache=True)
def _thinc_flux(am, a, ap, c, beta):
    """Volume of metal leaving the upwind cell through a face, as a fraction
    of the cell volume, signed like c (the face Courant number)."""
    eps = 1e-4
    if a < eps:
        return 0.0
    if a > 1.0 - eps:
        return c
    if (ap - a) * (a - am) <= 0.0:
        return c * a
    gam = 1.0 if ap > am else -1.0
    a1 = np.exp(gam * beta * (2.0 * a - 1.0))
    a3 = np.exp(beta)
    xt = np.log(a3 * (a3 - a1) / (a1 * a3 - 1.0)) / (2.0 * beta)
    if c > 0.0:
        f = 0.5 * (c + gam / beta * (_lcosh(beta * (1.0 - xt)) - _lcosh(beta * (1.0 - c - xt))))
    else:
        g = -c
        f = -0.5 * (g + gam / beta * (_lcosh(beta * (g - xt)) - _lcosh(beta * xt)))
    return f


@njit(cache=True)
def _attached(alpha, i, j, k):
    """True if the cell is bulk metal or has bulk metal among its 26
    neighbours (ghost layers included)."""
    if alpha[i, j, k] > 0.5:
        return True
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                if alpha[i + a, j + b, k + c] > 0.5:
                    return True
    return False


@njit(cache=True)
def remove_flotsam(alpha, E, T, mat, rho_g, cp_g):
    """Delete sub-grid wisps of metal that are not attached to bulk metal
    (they would otherwise drift with the gas). Returns the removed volume in
    cell units so the caller can feed it back in."""
    nx, ny, nz = alpha.shape
    removed = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = alpha[i, j, k]
                if a > 0.0 and a <= 0.5 and not _attached(alpha, i, j, k):
                    E[i, j, k] -= a * (mat[0] * h_metal(T[i, j, k], mat) - rho_g * cp_g * T[i, j, k])
                    alpha[i, j, k] = 0.0
                    removed += a
    return removed


@njit(cache=True)
def advect_sweep(alpha, E, T, vel, wgt, d, dt_h, mat, rho_g, cp_g, beta, Fa, FE, Fc, g, Tn):
    """One direction sweep. d = 0, 1, 2. wgt is |n_d| / sum|n| per cell.

    g (1 where alpha > 0.5 at the start of the step) and Tn (temperature at
    the start of the step) stay fixed over the three sweeps, which makes the
    dilatation correction sum to zero for a divergence-free velocity
    (Weymouth & Yue 2010), so metal volume and enthalpy are conserved."""
    nx, ny, nz = alpha.shape
    di = 1 if d == 0 else 0
    dj = 1 if d == 1 else 0
    dk = 1 if d == 2 else 0
    rho = mat[0]
    Fa[:] = 0.0
    FE[:] = 0.0
    Fc[:] = 0.0
    for i in range(1, nx - 1 + di):
        for j in range(1, ny - 1 + dj):
            for k in range(1, nz - 1 + dk):
                c = vel[i, j, k] * dt_h
                if c == 0.0:
                    continue
                if c > 0.0:
                    iu, ju, ku = i - di, j - dj, k - dk
                else:
                    iu, ju, ku = i, j, k
                a = alpha[iu, ju, ku]
                im, jm, km = iu - di, ju - dj, ku - dk
                ip, jp, kp = iu + di, ju + dj, ku + dk
                if a < 5e-3:
                    fa = 0.0          # traces stay put instead of drifting as mist
                elif im < 0 or jm < 0 or km < 0 or ip >= nx or jp >= ny or kp >= nz:
                    fa = c * a
                else:
                    am = alpha[im, jm, km]
                    ap = alpha[ip, jp, kp]
                    ft = _thinc_flux(am, a, ap, c, beta)
                    w = wgt[iu, ju, ku]
                    # downwind cell (the one receiving through this face)
                    adn = ap if c > 0.0 else am
                    if a < 0.5 and adn < 1e-6:
                        # Only the compact THINC flux may wet an empty cell.
                        # The diffusive upwind part would shed a mist of
                        # sub-grid metal into the gas.
                        fa = ft if (ap - a) * (a - am) > 0.0 else 0.0
                        if abs(fa) < 0.05 * abs(c):
                            fa = 0.0      # cut the tanh tail
                    else:
                        fa = w * ft + (1.0 - w) * c * a
                # bounds: cannot move more metal than the swept volume or the cell holds
                if c > 0.0:
                    fa = min(max(fa, 0.0), min(c, a))
                else:
                    fa = max(min(fa, 0.0), max(c, -a))
                Tu = T[iu, ju, ku]
                Fa[i, j, k] = fa
                Fc[i, j, k] = c
                FE[i, j, k] = fa * rho * h_metal(Tu, mat) + (c - fa) * rho_g * cp_g * Tu
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                dc = Fc[i + di, j + dj, k + dk] - Fc[i, j, k]
                gg = g[i, j, k]
                tn = Tn[i, j, k]
                alpha[i, j, k] += -(Fa[i + di, j + dj, k + dk] - Fa[i, j, k]) + gg * dc
                E[i, j, k] += (-(FE[i + di, j + dj, k + dk] - FE[i, j, k])
                               + (gg * rho * h_metal(tn, mat) + (1.0 - gg) * rho_g * cp_g * tn) * dc)


# --------------------------------------------------------------------------
# momentum
# --------------------------------------------------------------------------
@njit(cache=True)
def _vl(a, b):
    """van Leer limited slope from backward and forward differences."""
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@njit(cache=True)
def _dfd(f, i, j, k, d, vel, lo, hi):
    """Limited second-order upwind difference (times h) of f along d at
    (i, j, k). lo/hi bound the indices along d where f is meaningful."""
    di = 1 if d == 0 else 0
    dj = 1 if d == 1 else 0
    dk = 1 if d == 2 else 0
    m = i * di + j * dj + k * dk
    f0 = f[i, j, k]
    fm = f[i - di, j - dj, k - dk]
    fp = f[i + di, j + dj, k + dk]
    s0 = _vl(f0 - fm, fp - f0)
    if vel > 0.0:
        if m - 2 >= lo:
            fmm = f[i - 2 * di, j - 2 * dj, k - 2 * dk]
            sm = _vl(fm - fmm, f0 - fm)
        else:
            sm = 0.0
        return (f0 + 0.5 * s0) - (fm + 0.5 * sm)
    else:
        if m + 2 <= hi:
            fpp = f[i + 2 * di, j + 2 * dj, k + 2 * dk]
            sp = _vl(fp - f0, fpp - fp)
        else:
            sp = 0.0
        return (fp - 0.5 * sp) - (f0 - 0.5 * s0)


@njit(cache=True, parallel=True)
def predictor(u, v, w, us, vs, ws, alpha, T, fx, fy, fz, bx, by, bz,
              mat, rho_g, mu_m, mu_g, h, dt, darcy_c, gz, beta_T, gas_drag, s_block=0.95):
    """Explicit advection + diffusion + body forces, implicit Darcy drag.

    Writes the provisional velocity (us, vs, ws) and the projection
    coefficient 1/(rho + dt*A) on every face (bx, by, bz). fx, fy, fz are
    face forces per unit volume.
    """
    nx, ny, nz = alpha.shape
    NX, NY, NZ = nx - 2, ny - 2, nz - 2
    rho_m = mat[0]
    Tl = mat[4]
    ih = 1.0 / h
    ih2 = ih * ih
    bx[:] = 0.0
    by[:] = 0.0
    bz[:] = 0.0
    us[:] = 0.0
    vs[:] = 0.0
    ws[:] = 0.0

    for d in range(3):
        di = 1 if d == 0 else 0
        dj = 1 if d == 1 else 0
        dk = 1 if d == 2 else 0
        lo0 = 1 if d == 0 else 0
        lo1 = 1 if d == 1 else 0
        lo2 = 1 if d == 2 else 0
        hi0, hi1, hi2 = NX + 1, NY + 1, NZ + 1
        for i in prange(1 + di, NX + 1):
            for j in range(1 + dj, NY + 1):
                for k in range(1 + dk, NZ + 1):
                    aL = alpha[i - di, j - dj, k - dk]
                    aR = alpha[i, j, k]
                    af = 0.5 * (aL + aR)
                    rho = af * rho_m + (1.0 - af) * rho_g
                    mu = af * mu_m + (1.0 - af) * mu_g
                    # solid fraction seen by the face; a cell holding even a
                    # thin film of frozen metal (alpha > 5 %) counts as solid
                    sL = (1.0 - liquid_fraction(T[i - di, j - dj, k - dk], mat)) * min(1.0, 20.0 * aL)
                    sR = (1.0 - liquid_fraction(T[i, j, k], mat)) * min(1.0, 20.0 * aR)
                    S = max(sL, sR)
                    if S >= s_block:
                        continue  # frozen: face stays blocked
                    A = darcy_c * S * S / ((1.0 - S) ** 3 + 1e-3)
                    if af < 0.5:
                        A += rho * (1.0 - 2.0 * af) * gas_drag
                    if d == 0:
                        q = u
                        uc = u[i, j, k]
                        vc = 0.25 * (v[i - 1, j, k] + v[i, j, k] + v[i - 1, j + 1, k] + v[i, j + 1, k])
                        wc = 0.25 * (w[i - 1, j, k] + w[i, j, k] + w[i - 1, j, k + 1] + w[i, j, k + 1])
                        f = fx[i, j, k]
                    elif d == 1:
                        q = v
                        uc = 0.25 * (u[i, j - 1, k] + u[i + 1, j - 1, k] + u[i, j, k] + u[i + 1, j, k])
                        vc = v[i, j, k]
                        wc = 0.25 * (w[i, j - 1, k] + w[i, j, k] + w[i, j - 1, k + 1] + w[i, j, k + 1])
                        f = fy[i, j, k]
                    else:
                        q = w
                        uc = 0.25 * (u[i, j, k - 1] + u[i + 1, j, k - 1] + u[i, j, k] + u[i + 1, j, k])
                        vc = 0.25 * (v[i, j, k - 1] + v[i, j + 1, k - 1] + v[i, j, k] + v[i, j + 1, k])
                        wc = w[i, j, k]
                        Tf = 0.5 * (T[i, j, k - 1] + T[i, j, k])
                        f = fz[i, j, k] + rho * gz - af * rho_m * beta_T * (Tf - Tl) * gz
                    adv = (uc * _dfd(q, i, j, k, 0, uc, lo0, hi0)
                           + vc * _dfd(q, i, j, k, 1, vc, lo1, hi1)
                           + wc * _dfd(q, i, j, k, 2, wc, lo2, hi2)) * ih
                    q0 = q[i, j, k]
                    lap = (q[i + 1, j, k] + q[i - 1, j, k] + q[i, j + 1, k] + q[i, j - 1, k]
                           + q[i, j, k + 1] + q[i, j, k - 1] - 6.0 * q0) * ih2
                    expl = q0 + dt * (-adv + (mu * lap + f) / rho)
                    b = 1.0 / (rho + dt * A)
                    val = rho * expl * b
                    if d == 0:
                        us[i, j, k] = val
                        bx[i, j, k] = b
                    elif d == 1:
                        vs[i, j, k] = val
                        by[i, j, k] = b
                    else:
                        ws[i, j, k] = val
                        bz[i, j, k] = b
    # open top face: copy the face below, give it a gas-side coefficient
    for i in range(1, NX + 1):
        for j in range(1, NY + 1):
            a = alpha[i, j, NZ]
            sT = (1.0 - liquid_fraction(T[i, j, NZ], mat)) * a
            if sT < 0.95:
                ws[i, j, NZ + 1] = ws[i, j, NZ]
                bz[i, j, NZ + 1] = 1.0 / (a * rho_m + (1.0 - a) * rho_g)


@njit(cache=True)
def divergence(u, v, w, h, div):
    nx, ny, nz = div.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                div[i, j, k] = (u[i + 1, j, k] - u[i, j, k] + v[i, j + 1, k] - v[i, j, k]
                                + w[i, j, k + 1] - w[i, j, k]) / h


@njit(cache=True, parallel=True)
def _apply(p, bx, by, bz, ih2, out):
    nx, ny, nz = p.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                pc = p[i, j, k]
                out[i, j, k] = ih2 * (
                    bx[i, j, k] * (pc - p[i - 1, j, k]) + bx[i + 1, j, k] * (pc - p[i + 1, j, k])
                    + by[i, j, k] * (pc - p[i, j - 1, k]) + by[i, j + 1, k] * (pc - p[i, j + 1, k])
                    + bz[i, j, k] * (pc - p[i, j, k - 1]) + bz[i, j, k + 1] * (pc - p[i, j, k + 1]))


@njit(cache=True, parallel=True)
def pressure_solve(p, rhs, bx, by, bz, h, tol, maxit, r, z, q, Ap, dinv):
    """Jacobi-preconditioned conjugate gradient for
    -div(b grad p) = rhs, with p = 0 in the top ghost layer.
    Returns (iterations, final residual norm)."""
    nx, ny, nz = p.shape
    ih2 = 1.0 / (h * h)
    bnorm = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                dg = ih2 * (bx[i, j, k] + bx[i + 1, j, k] + by[i, j, k] + by[i, j + 1, k]
                            + bz[i, j, k] + bz[i, j, k + 1])
                if dg > 0.0:
                    dinv[i, j, k] = 1.0 / dg
                    bnorm += rhs[i, j, k] ** 2
                else:
                    dinv[i, j, k] = 0.0
                    p[i, j, k] = 0.0
    bnorm = np.sqrt(bnorm)
    if bnorm == 0.0:
        return 0, 0.0
    _apply(p, bx, by, bz, ih2, Ap)
    rz = 0.0
    rn = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if dinv[i, j, k] > 0.0:
                    r[i, j, k] = rhs[i, j, k] - Ap[i, j, k]
                else:
                    r[i, j, k] = 0.0
                z[i, j, k] = r[i, j, k] * dinv[i, j, k]
                q[i, j, k] = z[i, j, k]
                rz += r[i, j, k] * z[i, j, k]
                rn += r[i, j, k] ** 2
    rn = np.sqrt(rn)
    it = 0
    while rn > tol * bnorm and it < maxit:
        _apply(q, bx, by, bz, ih2, Ap)
        qAq = 0.0
        for i in prange(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    qAq += q[i, j, k] * Ap[i, j, k]
        if qAq <= 0.0:
            break
        a = rz / qAq
        rz_new = 0.0
        rn2 = 0.0
        for i in prange(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    p[i, j, k] += a * q[i, j, k]
                    rr = r[i, j, k] - a * Ap[i, j, k]
                    r[i, j, k] = rr
                    zz = rr * dinv[i, j, k]
                    z[i, j, k] = zz
                    rz_new += rr * zz
                    rn2 += rr * rr
        rn = np.sqrt(rn2)
        b = rz_new / rz
        rz = rz_new
        for i in prange(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    q[i, j, k] = z[i, j, k] + b * q[i, j, k]
        it += 1
    return it, rn / bnorm


@njit(cache=True)
def correct(u, v, w, us, vs, ws, p, bx, by, bz, h, dt):
    nx, ny, nz = p.shape
    c = dt / h
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                u[i, j, k] = us[i, j, k] - c * bx[i, j, k] * (p[i, j, k] - p[i - 1, j, k])
                v[i, j, k] = vs[i, j, k] - c * by[i, j, k] * (p[i, j, k] - p[i, j - 1, k])
                w[i, j, k] = ws[i, j, k] - c * bz[i, j, k] * (p[i, j, k] - p[i, j, k - 1])


# --------------------------------------------------------------------------
# interfacial forces
# --------------------------------------------------------------------------
@njit(cache=True)
def interface_forces(alpha, phi, T, n1, n2, n3, gmag, kappa, khf, fx, fy, fz, rho_m, rho_g, h,
                     sigma0, dsdT, T_ref, xt, yt, p_arc, s_arc, two_d,
                     lor_c, s_j, depth_L, ks, mat, tau_max=0., sigma_tau=.0025):
    """Surface tension (CSF, balanced with the pressure gradient), Marangoni
    shear, arc pressure and the analytical Lorentz force, as face forces per
    unit volume. Interfacial terms carry the usual 2*rho/(rho_m+rho_g)
    weighting so they act on the metal side of the smeared interface."""
    nx, ny, nz = alpha.shape
    fx[:] = 0.0
    fy[:] = 0.0
    fz[:] = 0.0
    rsum = rho_m + rho_g
    for d in range(3):
        di = 1 if d == 0 else 0
        dj = 1 if d == 1 else 0
        dk = 1 if d == 2 else 0
        for i in range(1 + di, nx - 1):
            for j in range(1 + dj, ny - 1):
                for k in range(1 + dk, nz - 1):
                    iL, jL, kL = i - di, j - dj, k - dk
                    aL = alpha[iL, jL, kL]
                    aR = alpha[i, j, k]
                    af = 0.5 * (aL + aR)
                    gL = gmag[iL, jL, kL]
                    gR = gmag[i, j, k]
                    f = 0.0
                    if gL * h > 1e-3 or gR * h > 1e-3:
                        rho = af * rho_m + (1.0 - af) * rho_g
                        wr = 2.0 * rho / rsum
                        dadx = (phi[i, j, k] - phi[iL, jL, kL]) / h
                        # curvature at the face
                        hL = khf[iL, jL, kL]
                        hR = khf[i, j, k]
                        if hL < 1e29 and hR < 1e29:
                            kf = 0.5 * (hL + hR)
                        elif hL < 1e29:
                            kf = hL
                        elif hR < 1e29:
                            kf = hR
                        elif gL * h > 1e-3 and gR * h > 1e-3:
                            kf = 0.5 * (kappa[iL, jL, kL] + kappa[i, j, k])
                        elif gL * h > 1e-3:
                            kf = kappa[iL, jL, kL]
                        else:
                            kf = kappa[i, j, k]
                        Tf = 0.5 * (T[iL, jL, kL] + T[i, j, k])
                        sig = sigma0 + dsdT * (Tf - T_ref)
                        if sig < 0.1 * sigma0:
                            sig = 0.1 * sigma0
                        f += sig * kf * dadx * wr
                        # face-centre position and arc pressure
                        x = (i - 0.5 - 0.5 * di) * h
                        y = (j - 0.5 - 0.5 * dj) * h
                        r2 = (x - xt) ** 2 if two_d else (x - xt) ** 2 + (y - yt) ** 2
                        f += p_arc * np.exp(-r2 / (2.0 * s_arc * s_arc)) * dadx * wr
                        if tau_max > 0.:
                            # Tangential projection of (x,y,0) at this face,
                            # with a Gaussian envelope normalised at sigma_tau.
                            tx, ty = x - xt, 0. if two_d else y - yt
                            nx0 = n1[iL,jL,kL] + n1[i,j,k]
                            ny0 = n2[iL,jL,kL] + n2[i,j,k]
                            nz0 = n3[iL,jL,kL] + n3[i,j,k]
                            n_sq = nx0**2 + ny0**2 + nz0**2
                            if n_sq > 1.e-12:
                                proj = (tx * nx0 + ty * ny0) / n_sq
                                tang = (tx - nx0 * proj if d == 0 else
                                        ty - ny0 * proj if d == 1 else -nz0 * proj)
                                tau = tau_max * np.exp(.5 * (1 - r2 / sigma_tau**2))
                                f += tau * tang / sigma_tau * .5 * (gL + gR) * wr
                        # Marangoni: dsigma/dT * (grad T - n (n.grad T)) * |grad alpha|
                        if dsdT != 0.0:
                            gm = 0.5 * (gL + gR)
                            nn1 = 0.5 * (n1[iL, jL, kL] + n1[i, j, k])
                            nn2 = 0.5 * (n2[iL, jL, kL] + n2[i, j, k])
                            nn3 = 0.5 * (n3[iL, jL, kL] + n3[i, j, k])
                            g1 = 0.0
                            g2 = 0.0
                            g3 = 0.0
                            for s in range(2):
                                ii = iL if s == 0 else i
                                jj = jL if s == 0 else j
                                kk = kL if s == 0 else k
                                g1 += 0.25 * (T[ii + 1, jj, kk] - T[ii - 1, jj, kk]) / h
                                g2 += 0.25 * (T[ii, jj + 1, kk] - T[ii, jj - 1, kk]) / h
                                g3 += 0.25 * (T[ii, jj, kk + 1] - T[ii, jj, kk - 1]) / h
                            if d == 0:
                                g1 = (T[i, j, k] - T[iL, jL, kL]) / h
                            elif d == 1:
                                g2 = (T[i, j, k] - T[iL, jL, kL]) / h
                            else:
                                g3 = (T[i, j, k] - T[iL, jL, kL]) / h
                            ndg = nn1 * g1 + nn2 * g2 + nn3 * g3
                            if d == 0:
                                ft = g1 - nn1 * ndg
                            elif d == 1:
                                ft = g2 - nn2 * ndg
                            else:
                                ft = g3 - nn3 * ndg
                            f += dsdT * ft * gm * wr
                    # Lorentz force (Tsao & Wu closed form), metal only
                    if lor_c != 0.0 and af > 0.5:
                        x = (i - 0.5 - 0.5 * di) * h
                        y = (j - 0.5 - 0.5 * dj) * h
                        zc = (k - 0.5 - 0.5 * dk) * h
                        ksurf = ks[i, j]
                        zs = ksurf * h
                        dep = zs - zc
                        if dep < 0.0:
                            dep = 0.0
                        fac = 1.0 - dep / depth_L
                        if fac > 0.0:
                            rx = x - xt
                            ry = 0.0 if two_d else y - yt
                            r = np.sqrt(rx * rx + ry * ry)
                            if r < 1e-7:
                                r = 1e-7
                            e = np.exp(-r * r / (2.0 * s_j * s_j))
                            if d == 2:
                                # axial component, pointing down into the pool
                                f -= lor_c / (depth_L * r * r) * (1.0 - e) ** 2 * fac * af
                            else:
                                fr = -lor_c / (s_j * s_j * r) * e * (1.0 - e) * fac * fac * af
                                f += fr * (rx / r if d == 0 else ry / r)
                    if d == 0:
                        fx[i, j, k] = f
                    elif d == 1:
                        fy[i, j, k] = f
                    else:
                        fz[i, j, k] = f


# --------------------------------------------------------------------------
# energy: conduction, arc heating, surface losses
# --------------------------------------------------------------------------
@njit(cache=True)
def _k_cell(a, T, mat, k_g):
    fl = liquid_fraction(T, mat)
    return a * (mat[6] + fl * (mat[7] - mat[6])) + (1.0 - a) * k_g


@njit(cache=True, parallel=True)
def energy_sources(E, alpha, T, gmag, ks, mat, rho_g, cp_g, k_g, h, dt,
                   xt, yt, q0, s_q, two_d, T_amb, h_conv, emis,
                   evap_on, T_boil, L_vap, M, L_far, sym_y, dE, kc):
    """Explicit conduction + arc heat on the pool surface + convection,
    radiation and evaporation losses on every metal/gas interface.
    dE and kc are work arrays."""
    nx, ny, nz = alpha.shape
    SB = 5.670374e-8
    ih2 = 1.0 / (h * h)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                kc[i, j, k] = _k_cell(alpha[i, j, k], T[i, j, k], mat, k_g)
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                Tc = T[i, j, k]
                a = alpha[i, j, k]
                kcc = kc[i, j, k]
                s = 0.0
                nwall = 0
                if i > 1:
                    kn = kc[i - 1, j, k]
                    s += 2.0 * kcc * kn / (kcc + kn) * (T[i - 1, j, k] - Tc)
                else:
                    nwall += 1
                if i < nx - 2:
                    kn = kc[i + 1, j, k]
                    s += 2.0 * kcc * kn / (kcc + kn) * (T[i + 1, j, k] - Tc)
                else:
                    nwall += 1
                if j > 1:
                    kn = kc[i, j - 1, k]
                    s += 2.0 * kcc * kn / (kcc + kn) * (T[i, j - 1, k] - Tc)
                elif not (two_d or sym_y):
                    nwall += 1
                if j < ny - 2:
                    kn = kc[i, j + 1, k]
                    s += 2.0 * kcc * kn / (kcc + kn) * (T[i, j + 1, k] - Tc)
                elif not two_d:
                    nwall += 1
                if k > 1:
                    kn = kc[i, j, k - 1]
                    s += 2.0 * kcc * kn / (kcc + kn) * (T[i, j, k - 1] - Tc)
                else:
                    nwall += 1
                kn = kc[i, j, k + 1]          # top ghost is ambient gas
                s += 2.0 * kcc * kn / (kcc + kn) * (T[i, j, k + 1] - Tc)
                s *= ih2
                # far-field sink through the cut side/bottom walls of the substrate
                if nwall > 0 and L_far > 0.0 and a > 0.5:
                    s -= nwall * kcc * (Tc - T_amb) / (L_far * h)
                # surface losses
                g = gmag[i, j, k]
                if g * h > 1e-3 and a > 0.05:
                    ql = h_conv * (Tc - T_amb) + emis * SB * (Tc ** 4 - T_amb ** 4)
                    if evap_on and Tc > 0.6 * T_boil:
                        ql += evaporation_flux(Tc, T_boil, L_vap, M, 0.18)
                    loss = ql * g
                    # never remove more than half the excess enthalpy in one step
                    cap = 0.5 * (E[i, j, k] - mix_energy(a, T_amb, mat, rho_g, cp_g)) / dt
                    if loss > cap:
                        loss = max(cap, 0.0)
                    s -= loss
                dE[i, j, k] = s
    # arc heat flux onto the top cell of each metal column
    if q0 > 0.0:
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                k = ks[i, j]
                if k < 1:
                    continue
                x = (i - 0.5) * h
                y = (j - 0.5) * h
                r2 = (x - xt) ** 2 if two_d else (x - xt) ** 2 + (y - yt) ** 2
                dE[i, j, k] += q0 * np.exp(-r2 / (2.0 * s_q * s_q)) / h
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                E[i, j, k] += dt * dE[i, j, k]

"""Distortion and residual stress by the layer-wise inherent strain method.

A linear-elastic hexahedral finite-element model on a coarsened copy of the
thermal voxel grid. Layers are activated in build order; each new layer is
born with a prescribed shrinkage strain (the "inherent strain"), the structure
is re-equilibrated, and stresses accumulate. Finally the clamps are released.

This is a reduced model: it reproduces the layer-by-layer build-up of bending
and the spring-back on release at a small fraction of the cost of a transient
elasto-plastic analysis, but the inherent strain is a calibration input, not
a prediction. See docs/theory.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..materials import Material

_GP = np.array([-1.0, 1.0]) / np.sqrt(3.0)
_NODES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
# node offsets (i, j, k) of the 8 corners in the same order
_OFF = ((_NODES + 1) / 2).astype(int)


def elasticity_matrix(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _B(xi, eta, zeta, d):
    """6 x 24 strain-displacement matrix of a box element with edge lengths d.
    Strain order: xx, yy, zz, xy, yz, zx (engineering shear)."""
    dN = np.zeros((8, 3))
    for a in range(8):
        sx, sy, sz = _NODES[a]
        dN[a] = [sx * (1 + sy * eta) * (1 + sz * zeta) / 8 * 2 / d[0],
                 sy * (1 + sx * xi) * (1 + sz * zeta) / 8 * 2 / d[1],
                 sz * (1 + sx * xi) * (1 + sy * eta) / 8 * 2 / d[2]]
    B = np.zeros((6, 24))
    for a in range(8):
        x, y, z = dN[a]
        B[0, 3 * a] = x
        B[1, 3 * a + 1] = y
        B[2, 3 * a + 2] = z
        B[3, 3 * a], B[3, 3 * a + 1] = y, x
        B[4, 3 * a + 1], B[4, 3 * a + 2] = z, y
        B[5, 3 * a], B[5, 3 * a + 2] = z, x
    return B


def _G(xi, eta, zeta, d):
    """Strain matrix (6 x 9) of the three incompatible bubble modes
    1 - xi^2, 1 - eta^2, 1 - zeta^2, each in x, y and z."""
    dP = np.array([[-2 * xi * 2 / d[0], 0, 0], [0, -2 * eta * 2 / d[1], 0], [0, 0, -2 * zeta * 2 / d[2]]])
    G = np.zeros((6, 9))
    for a in range(3):
        x, y, z = dP[a]
        G[0, 3 * a] = x
        G[1, 3 * a + 1] = y
        G[2, 3 * a + 2] = z
        G[3, 3 * a], G[3, 3 * a + 1] = y, x
        G[4, 3 * a + 1], G[4, 3 * a + 2] = z, y
        G[5, 3 * a], G[5, 3 * a + 2] = z, x
    return G


def element_matrices(d, D):
    """Stiffness, the map from a uniform initial strain to nodal forces, and
    the centroid B matrix.

    8-node brick with Wilson incompatible modes, condensed out statically.
    For box-shaped elements this passes the patch test and bends without the
    shear locking of the plain trilinear brick.
    """
    vol = float(np.prod(d))
    Bc = _B(0, 0, 0, d)
    Kuu = np.zeros((24, 24))
    Kua = np.zeros((24, 9))
    Kaa = np.zeros((9, 9))
    for xi in _GP:
        for eta in _GP:
            for zeta in _GP:
                B = _B(xi, eta, zeta, d)
                G = _G(xi, eta, zeta, d)
                Kuu += B.T @ D @ B * vol / 8
                Kua += B.T @ D @ G * vol / 8
                Kaa += G.T @ D @ G * vol / 8
    Ke = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    Ke = 0.5 * (Ke + Ke.T)
    Fe = Bc.T @ D * vol            # nodal force = Fe @ eps0 (bubble modes carry none)
    return Ke, Fe, Bc


# Named settings of the inherent-strain model: the fractions of the thermal shrinkage applied along
# the bead, across it in the plane, and vertically. Each was set on one experiment and fails on the
# other (docs/validation.md). None predicts the effect of the order of the passes.
DISTORTION_SETTINGS = {
    "wall": dict(fractions=(1.0, 0.0, 0.0),
                 calibrated_on="a four-layer single-bead steel wall (Ding et al. 2011): 2.6 of 3.4 mm of bow",
                 fails_on="multi-bead blocks: wrong sign for raster beads parallel to a clamped edge",
                 use_for="long single-bead walls"),
    "block": dict(fractions=(0.35, 1.5, 0.0),
                  calibrated_on="an 80 mm multi-bead block in four patterns (Li et al. 2021): free end within 8 to 37 %",
                  fails_on="single-bead walls: 1.2 of 3.4 mm of bow",
                  use_for="solid multi-bead sections"),
    "isotropic": dict(fractions=(1.0, 1.0, 1.0),
                      calibrated_on="nothing: plain thermal shrinkage in every direction",
                      fails_on="wall 1.6 of 3.4 mm; block right in size but blind to the pattern",
                      use_for="a first order of magnitude when the part is neither a wall nor a block"),
}


@dataclass
class DistortionResult:
    origin: np.ndarray
    d: np.ndarray
    shape: tuple                 # elements (ex, ey, ez)
    active: np.ndarray           # bool per element
    u_clamped: np.ndarray        # (nx+1, ny+1, nz+1, 3) nodal displacement before release
    u: np.ndarray                # after release
    stress_clamped: np.ndarray   # (ex, ey, ez, 6)
    stress: np.ndarray
    n_steps: int

    @staticmethod
    def von_mises(s):
        xx, yy, zz, xy, yz, zx = np.moveaxis(s, -1, 0)
        return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
                       + 3 * (xy ** 2 + yz ** 2 + zx ** 2))

    def _node_mask(self):
        m = np.zeros(np.array(self.shape) + 1, dtype=bool)
        for o in _OFF:
            m[o[0]:o[0] + self.shape[0], o[1]:o[1] + self.shape[1], o[2]:o[2] + self.shape[2]] |= self.active
        return m

    def summary(self):
        nm = self._node_mask()
        mag = np.linalg.norm(self.u, axis=-1)
        vm = self.von_mises(self.stress)[self.active]
        vmc = self.von_mises(self.stress_clamped)[self.active]
        base = self.u[:, :, 0, 2][nm[:, :, 0]]
        return dict(
            elements=int(self.active.sum()), element_size=self.d.tolist(), steps=self.n_steps,
            max_displacement=float(mag[nm].max()),
            max_displacement_z=float(np.abs(self.u[..., 2][nm]).max()),
            substrate_bow=float(base.max() - base.min()),
            max_von_mises=float(vm.max()), mean_von_mises=float(vm.mean()),
            max_von_mises_clamped=float(vmc.max()),
        )

    def to_vtk(self, path):
        from ..io_vtk import write_vti_legacy
        uc = np.zeros(self.shape + (3,))
        for o in _OFF:
            uc += self.u[o[0]:o[0] + self.shape[0], o[1]:o[1] + self.shape[1], o[2]:o[2] + self.shape[2]] / 8
        return write_vti_legacy(path, self.origin, self.d, {
            "active": self.active.astype(float),
            "von_mises": self.von_mises(self.stress) * self.active,
            "von_mises_clamped": self.von_mises(self.stress_clamped) * self.active,
            "sigma_xx": self.stress[..., 0] * self.active,
            "displacement": uc * self.active[..., None]})


class InherentStrainModel:
    """Layer-wise inherent strain analysis on a structured hex mesh.

    Parameters
    ----------
    active : bool array (ex, ey, ez), elements that exist at the end of the build
    group  : int array, activation step of each element (-1 = present from the start)
    d      : element edge lengths
    inherent_strain : (exx, eyy, ezz) applied to every newly activated element,
        or None for the default -(1 - nu) * yield / E in-plane (the strain that
        leaves a fully restrained layer at yield), zero through the thickness.
        It may also be a field, one strain per element, of shape (ex, ey, ez, 3)
        or (ex, ey, ez, 6) with engineering shear (xy, yz, zx): this is how a
        strain along the bead is given when beads run in different directions
        (see ``along_direction``).
    substrate_strain : optional array (ex, ey, ez) of in-plane strain,
        (ex, ey, ez, 3) of (exx, eyy, ezz), or (ex, ey, ez, 6), for elements that exist from the
        start: the plate under the bead, which also yields. Applied when the
        first layer is laid. See ``plastic_strain_from_peak_temperature``.
    yield_cap : if True the von Mises stress is capped at yield (elastic,
        perfectly plastic), by initial-strain iterations in every step.
    yield_field : optional array (ex, ey, ez) of yield stress per element
        (plate and filler often differ); default is the material's.
    """

    def __init__(self, material: Material, active, group, d, origin=(0, 0, 0),
                 inherent_strain=None, substrate_strain=None, yield_cap=False, yield_field=None):
        self.mat = material
        self.active = np.asarray(active, dtype=bool)
        self.group = np.asarray(group, dtype=int)
        self.d = np.asarray(d, dtype=float)
        self.origin = np.asarray(origin, dtype=float)
        if inherent_strain is None:
            e = -(1 - material.poisson) * material.yield_stress / material.youngs
            inherent_strain = (e, e, 0.0)
        e0 = np.asarray(inherent_strain, dtype=float)
        if e0.ndim == 1:                                      # the same strain everywhere
            self.eps0 = np.array(list(e0) + [0, 0, 0], dtype=float)
            self.eps_field = None
        else:                                                 # one strain per element
            if e0.shape[:3] != self.active.shape or e0.shape[-1] not in (3, 6):
                raise ValueError("an inherent-strain field must have shape (ex, ey, ez, 3) or (ex, ey, ez, 6)")
            self.eps_field = np.zeros(self.active.shape + (6,))
            self.eps_field[..., :e0.shape[-1]] = e0
            self.eps0 = self.eps_field[self.active & (self.group >= 0)].mean(axis=0)
        self.yield_cap = bool(yield_cap)
        self.sy = (np.full(self.active.shape, material.yield_stress) if yield_field is None
                   else np.asarray(yield_field, dtype=float))
        self.eps_sub = None
        if substrate_strain is not None:
            e = np.asarray(substrate_strain, dtype=float)
            if e.ndim == 3:                                   # one in-plane value per element
                e = np.stack([e, e, np.zeros_like(e)], axis=-1)
            self.eps_sub = np.zeros(self.active.shape + (6,))
            self.eps_sub[..., :e.shape[-1]] = np.where((self.active & (self.group < 0))[..., None], e, 0.0)
        self.D = elasticity_matrix(material.youngs, material.poisson)
        self.Ke, self.Fe, self.Bc = element_matrices(self.d, self.D)
        ex, ey, ez = self.active.shape
        self.shape = (ex, ey, ez)
        self.nn = (ex + 1, ey + 1, ez + 1)
        nid = np.arange(np.prod(self.nn)).reshape(self.nn)
        self.conn = np.stack([nid[o[0]:o[0] + ex, o[1]:o[1] + ey, o[2]:o[2] + ez] for o in _OFF], axis=-1)
        self.edof = (3 * self.conn[..., :, None] + np.arange(3)).reshape(ex, ey, ez, 24)

    @classmethod
    def from_thermal(cls, thermal, material=None, coarsen=(3, 3, 1), layers_per_step=1,
                     inherent_strain=None, setting=None, fractions=None, T_cut=1273.0,
                     plate_yield=None, deposit_yield=None):
        """Build the mesh by coarsening a finished ThermalModel.

        setting   "wall", "block" or "isotropic" (see DISTORTION_SETTINGS), or None for the
                  uniform elastic default of earlier versions. With a setting the deposit gets
                  its thermal shrinkage along and across each bead in the fractions of that
                  setting, taken from the direction the thermal model recorded for every voxel;
                  the plate gets the plastic strain of its peak temperature, distributed the
                  same way; and the stress is capped at yield.
        fractions (along, across, vertical) overrides the setting's.
        """
        cx, cy, cz = coarsen
        act = thermal.t_act < 1e29
        nx, ny, nz = (np.array(act.shape) // np.array(coarsen)) * np.array(coarsen)
        # keep the top of the part: drop cells from the bottom of the substrate if needed
        z0 = act.shape[2] - nz
        blk = lambda a: a[:nx, :ny, z0:].reshape((nx // cx, cx, ny // cy, cy, nz // cz, cz) + a.shape[3:])
        frac = blk(act).mean(axis=(1, 3, 5))
        lay = blk(thermal.layer_of).max(axis=(1, 3, 5))
        active = frac >= 0.5
        group = np.where(lay >= 0, lay // layers_per_step, -1)
        origin = thermal.origin + np.array([0, 0, z0]) * thermal.d
        mat = material or thermal.mat
        d = thermal.d * np.array(coarsen)
        if setting is None and fractions is None:
            return cls(mat, active, group, d, origin, inherent_strain)
        if fractions is None:
            if setting not in DISTORTION_SETTINGS:
                raise ValueError(f"unknown distortion setting {setting!r}; choose from {sorted(DISTORTION_SETTINGS)}")
            fractions = DISTORTION_SETTINGS[setting]["fractions"]
        fl, ft, fv = fractions
        T0 = float(thermal.cfg.T_ambient)
        dirn = blk(thermal.bead_direction()).mean(axis=(1, 3, 5))
        nrm = np.linalg.norm(dirn, axis=-1, keepdims=True)
        dirn = np.divide(dirn, nrm, out=np.zeros_like(dirn), where=nrm > 1e-9)
        nodir = (nrm[..., 0] <= 1e-9)
        dirn[nodir] = (1.0, 0.0, 0.0)                         # beads that cancel in a coarse element: no preferred direction
        across = np.stack([-dirn[..., 1], dirn[..., 0], np.zeros(active.shape)], axis=-1)
        up = np.zeros(active.shape + (3,)); up[..., 2] = 1.0
        mix = lambda e, a, b, c: (cls.along_direction(a * e, dirn) + cls.along_direction(b * e, across)
                                  + cls.along_direction(c * e, up))
        e_dep = cls.thermal_shrinkage(mat, T_cut=T_cut, T0=T0)[0]
        fbar = 0.5 * (fl + ft)
        strain = np.where(nodir[..., None], mix(e_dep, fbar, fbar, fv), mix(e_dep, fl, ft, fv))
        sy_p = mat.yield_stress if plate_yield is None else plate_yield
        sy_d = mat.yield_stress if deposit_yield is None else deposit_yield
        Tp = blk(thermal.Tpeak).mean(axis=(1, 3, 5))
        e_p = cls.plastic_strain_from_peak_temperature(Tp, mat, T_cut=T_cut, T0=T0, yield_stress=sy_p)[..., 0]
        sub = np.where(nodir[..., None], mix(e_p, fbar, fbar, -2 * fbar), mix(e_p, fl, ft, -(fl + ft)))
        sub[group >= 0] = 0.0
        sy = np.where(group >= 0, sy_d, sy_p)
        return cls(mat, active, group, d, origin, inherent_strain=strain, substrate_strain=sub,
                   yield_cap=True, yield_field=sy)

    @staticmethod
    def thermal_shrinkage(material: Material, T_cut=1273.0, T0=300.0):
        """Inherent strain (exx, eyy, ezz) of deposited metal as plain thermal contraction
        from the temperature below which it carries stress (T_cut) to T0. It is several
        times the yield strain, so use it with ``yield_cap=True``: the cap, not the strain,
        then sets the stress, as in a real bead."""
        e = -material.cte * (T_cut - T0)
        return (e, e, e)

    @staticmethod
    def along_direction(e, direction):
        """Strain e along the unit vectors ``direction`` (..., 3) and none across them, as the six
        components (xx, yy, zz, xy, yz, zx) with engineering shear: e d d^T. ``e`` may be an
        array matching the leading shape. This is the strain of a bead that shrinks along its
        length, for a bead in any direction."""
        d = np.asarray(direction, dtype=float)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        d = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
        e = np.asarray(e, dtype=float)[..., None] if np.ndim(e) else float(e)
        return e * np.stack([d[..., 0] ** 2, d[..., 1] ** 2, d[..., 2] ** 2, 2 * d[..., 0] * d[..., 1],
                             2 * d[..., 1] * d[..., 2], 2 * d[..., 2] * d[..., 0]], axis=-1)

    @staticmethod
    def plastic_strain_from_peak_temperature(T_peak, material: Material, T_cut=1273.0, T0=300.0, yield_stress=None):
        """Strain left in metal that was heated to T_peak while held by cold metal around it.

        Held in its plane, it yields in compression once cte * dT exceeds yield / E and
        keeps the excess as plastic strain: e = -(cte * dT - yield / E) in the plane,
        -2 e through the thickness (plastic flow keeps volume). Zero where the plate
        stayed cool. Returns an array (..., 3); use it as ``substrate_strain`` with
        ``yield_cap=True``, which handles the yielding back in tension on cooling."""
        sy = material.yield_stress if yield_stress is None else yield_stress
        dT = np.minimum(np.asarray(T_peak, dtype=float), T_cut) - T0
        e = -np.clip(material.cte * dT - sy / material.youngs, 0.0, None)
        return np.stack([e, e, -2 * e], axis=-1)

    # ---------------------------------------------------------------- solve
    def _factor(self, K, fixed):
        """Solver for K with the fixed dofs removed: returns f -> u. Factorises once when small enough."""
        n = K.shape[0]
        used = np.zeros(n, dtype=bool)
        used[np.unique(K.indices)] = True
        idx = np.nonzero(used & ~fixed)[0]
        if idx.size == 0:
            return lambda f: np.zeros(n)
        Kff = K[idx][:, idx].tocsc()
        if idx.size < 60000:
            lu = spla.splu(Kff)

            def solve(f):
                u = np.zeros(n)
                u[idx] = lu.solve(f[idx])
                return u
        else:
            M = sp.diags(1.0 / Kff.diagonal())

            def solve(f):
                u = np.zeros(n)
                sol, info = spla.cg(Kff, f[idx], M=M, rtol=1e-8, maxiter=20000)
                if info != 0:
                    raise RuntimeError(f"distortion solve did not converge (info={info})")
                u[idx] = sol
                return u
        return solve

    def _plastic_strain(self, stress, mask):
        """Strain increment (ne, 6) that returns the von Mises stress of the masked elements to yield."""
        s = stress[mask]
        p = s[:, :3].mean(axis=1)
        dev = s.copy()
        dev[:, :3] -= p[:, None]
        vm = np.sqrt(1.5 * (np.sum(dev[:, :3] ** 2, axis=1) + 2 * np.sum(dev[:, 3:] ** 2, axis=1)))
        sy = self.sy[mask]
        over = np.clip(1.0 - sy / np.maximum(vm, 1e-9), 0.0, None)
        dsig = dev * over[:, None]                       # deviatoric stress to remove
        G = self.mat.youngs / (2 * (1 + self.mat.poisson))
        deps = dsig / (2 * G)
        deps[:, 3:] *= 2.0                               # engineering shear
        return deps, float((vm / sy).max()) if len(vm) else 0.0

    def _equilibrate(self, solve, mask, deps, state, tol=0.01, max_iter=60):
        """Add the strain increment deps (ne, 6) to the masked elements, solve, and
        (with yield_cap) iterate plastic corrections until the stress is within tol of yield."""
        u, Ue, stress, eps_tot = state
        n = u.size
        ed = self.edof[mask]
        DB = self.D @ self.Bc
        for it in range(max_iter + 1):
            f = np.zeros(n)
            np.add.at(f, ed.ravel(), (deps @ self.Fe.T).ravel())
            du = solve(f)
            u += du
            Ue[mask] += du[ed]
            stress[mask] += du[ed] @ DB.T - deps @ self.D.T
            eps_tot[mask] += deps
            if not self.yield_cap:
                break
            deps, ratio = self._plastic_strain(stress, mask)
            if ratio <= 1.0 + tol or it == max_iter:
                break
        return u, Ue, stress, eps_tot

    def _attached(self, mask, fixed_nodes):
        """The elements of mask that are joined, face to face, to an element holding a clamped node.
        Anything else is a free body at this step (metal laid before what will hold it) and cannot be solved."""
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n <= 1:
            return mask
        ex, ey, ez = self.shape
        held = np.zeros(self.shape, dtype=bool)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    held |= fixed_nodes[a:a + ex, b:b + ey, c:c + ez]
        keep = np.unique(lab[held & mask])
        return mask & np.isin(lab, keep[keep > 0])

    def _assemble(self, mask):
        ed = self.edof[mask]                     # (ne, 24)
        ne = len(ed)
        rows = np.repeat(ed, 24, axis=1).ravel()
        cols = np.tile(ed, (1, 24)).ravel()
        vals = np.tile(self.Ke.ravel(), ne)
        n = 3 * int(np.prod(self.nn))
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

    def _solve(self, K, f, fixed):
        n = K.shape[0]
        used = np.zeros(n, dtype=bool)
        used[np.unique(K.indices)] = True
        free = used & ~fixed
        idx = np.nonzero(free)[0]
        u = np.zeros(n)
        if idx.size == 0:
            return u
        Kff = K[idx][:, idx].tocsc()
        if idx.size < 60000:
            u[idx] = spla.spsolve(Kff, f[idx])
        else:
            M = sp.diags(1.0 / Kff.diagonal())
            sol, info = spla.cg(Kff, f[idx], M=M, rtol=1e-8, maxiter=20000)
            if info != 0:
                raise RuntimeError(f"distortion solve did not converge (info={info})")
            u[idx] = sol
        return u

    def run(self, clamp="bottom", verbose=False, release=True) -> DistortionResult:
        """clamp: "bottom" fixes every node on the underside of the plate
        during the build; "corners" fixes only the four bottom corner regions;
        a boolean array over the nodes (ex + 1, ey + 1, ez + 1) fixes those nodes.
        release: False keeps the clamp on, for a part measured in its fixture; the
        released state then equals the clamped one."""
        ex, ey, ez = self.shape
        n = 3 * int(np.prod(self.nn))
        nid = np.arange(np.prod(self.nn)).reshape(self.nn)
        fixed = np.zeros(n, dtype=bool)
        if not isinstance(clamp, str):
            cm = np.asarray(clamp, dtype=bool)
            if cm.shape != self.nn:
                raise ValueError(f"a clamp given as nodes must have shape {self.nn}")
            bn = nid[cm].ravel()
        elif clamp == "bottom":
            bn = nid[:, :, 0].ravel()
        else:
            m = max(1, ex // 8), max(1, ey // 8)
            bn = np.concatenate([nid[:m[0] + 1, :m[1] + 1, 0].ravel(), nid[-m[0] - 1:, :m[1] + 1, 0].ravel(),
                                 nid[:m[0] + 1, -m[1] - 1:, 0].ravel(), nid[-m[0] - 1:, -m[1] - 1:, 0].ravel()])
        fixed[(3 * bn[:, None] + np.arange(3)).ravel()] = True
        fixed_nodes = np.zeros(self.nn, dtype=bool); fixed_nodes.ravel()[bn] = True

        DB = self.D @ self.Bc
        u = np.zeros(n)
        Ue = np.zeros(self.shape + (24,))     # element nodal displacement since birth
        stress = np.zeros(self.shape + (6,))
        eps_tot = np.zeros(self.shape + (6,))  # inherent plus plastic strain of each element
        state = (u, Ue, stress, eps_tot)
        steps = sorted(g for g in np.unique(self.group[self.active]) if g >= 0)
        strained = np.zeros(self.shape, dtype=bool)          # elements that have received their inherent strain
        for i, g in enumerate(steps):
            mask = self._attached(self.active & (self.group <= g), fixed_nodes)
            new = mask & (self.group >= 0) & ~strained        # born now, or born earlier and only now attached
            strained |= new
            solve = self._factor(self._assemble(mask), fixed)
            deps = np.where(new[mask][:, None], self.eps0[None, :] if self.eps_field is None else self.eps_field[mask], 0.0)
            if i == 0 and self.eps_sub is not None:
                deps = deps + self.eps_sub[mask]
            state = self._equilibrate(solve, mask, deps, state)
            if verbose:
                print(f"  layer group {g}: {int(mask.sum())} elements, max |u| = {np.abs(state[0]).max()*1e3:.3f} mm")
        u, Ue, stress, eps_tot = state
        u_clamped = u.copy()
        s_clamped = stress.copy()
        if not release:
            Uc = u_clamped.reshape(self.nn + (3,))
            return DistortionResult(self.origin, self.d, self.shape, self.active, Uc, Uc.copy(),
                                    s_clamped, s_clamped.copy(), len(steps))

        # release: remove the clamps, hold rigid-body motion with a 3-2-1 support
        mask = self.active
        K = self._assemble(mask)
        fint = np.zeros(n)
        fe = Ue[mask] @ self.Ke - eps_tot[mask] @ self.Fe.T      # Ke is symmetric
        np.add.at(fint, self.edof[mask].ravel(), fe.ravel())
        bot = np.argwhere(self.active[:, :, 0])
        if len(bot) == 0:
            raise ValueError("no active elements on the bottom of the mesh")
        i0, j0 = bot[np.lexsort((bot[:, 1], bot[:, 0]))][0]
        cand = bot[bot[:, 1] == j0]
        i1 = cand[:, 0].max() + 1
        cand = bot[bot[:, 0] == i0]
        j1 = cand[:, 1].max() + 1
        fr = np.zeros(n, dtype=bool)
        a, b, c = nid[i0, j0, 0], nid[i1, j0, 0], nid[i0, j1, 0]
        fr[[3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2]] = True
        solve = self._factor(K, fr)
        du = solve(-fint)
        u_rel = u + du
        stress = stress.copy()
        stress[mask] += du[self.edof[mask]] @ DB.T
        if self.yield_cap:                                # unloading is nearly elastic; correct what is not
            state = self._equilibrate(solve, mask, self._plastic_strain(stress, mask)[0],
                                      (u_rel, Ue.copy(), stress, eps_tot.copy()))
            u_rel, stress = state[0], state[2]
        U = u_rel.reshape(self.nn + (3,))
        Uc = u_clamped.reshape(self.nn + (3,))
        return DistortionResult(self.origin, self.d, self.shape, self.active, Uc, U,
                                s_clamped, stress, len(steps))


def estimate_distortion(thermal, setting="isotropic", clamp="bottom", release=True, coarsen=(3, 3, 1),
                        layers_per_step=1, material=None, **kw) -> dict:
    """Distortion of a finished thermal run with one of the named settings, with what it is worth.

    Returns the summary of the result (max_displacement, substrate_bow, ...) plus the setting, what
    it was calibrated on, where it fails, a plain statement of confidence, and the DistortionResult
    itself under "result". Use "wall" for long single-bead walls and "block" for solid multi-bead
    sections; for anything else the answer is an order of magnitude at best.
    """
    if setting not in DISTORTION_SETTINGS:
        raise ValueError(f"unknown distortion setting {setting!r}; choose from {sorted(DISTORTION_SETTINGS)}")
    info = DISTORTION_SETTINGS[setting]
    fem = InherentStrainModel.from_thermal(thermal, material=material, coarsen=coarsen, layers_per_step=layers_per_step,
                                           setting=setting, **kw)
    res = fem.run(clamp=clamp, release=release)
    confidence = ("order of magnitude only: the setting was calibrated on " + info["calibrated_on"]
                  + "; it fails on " + info["fails_on"] + "; the order of the passes is not modelled")
    return dict(res.summary(), setting=setting, fractions=list(info["fractions"]), calibrated_on=info["calibrated_on"],
                fails_on=info["fails_on"], use_for=info["use_for"], confidence=confidence, released=bool(release),
                result=res)


def plausible_distortion(dist: dict, thermal) -> str | None:
    """None if the distortion result could be physical, else the reason it cannot."""
    m, bow = dist.get("max_displacement"), dist.get("substrate_bow")
    if m is None or not np.isfinite(m) or (bow is not None and not np.isfinite(bow)):
        return "not finite"
    size = float(max(n * d for n, d in zip(thermal.T.shape, thermal.d)))
    if m > 0.5 * size:
        return f"{1e3 * m:.3g} mm, more than half the {1e3 * size:.0f} mm domain"
    return None


def estimate_distortion_checked(thermal, setting="isotropic", clamp="bottom", fallbacks=("block", "wall"), **kw):
    """``estimate_distortion`` that does not stop the build on a bad answer.

    Tries ``setting`` and then each of ``fallbacks``. A setting is passed over when its solve fails or its answer is
    implausible (not finite, or more than half the domain: run 1 of the Karade impeller gave 3.8e12 mm with
    'isotropic' on 9 mm elements). Returns (result or None, warnings); the result names the setting used in
    "setting" and, when it is not the one asked for, the one asked for in "requested_setting"."""
    warnings = []
    for s in (setting,) + tuple(f for f in fallbacks if f != setting):
        try:
            dist = estimate_distortion(thermal, setting=s, clamp=clamp, **kw)
        except Exception as e:                              # a failed solve: try the next setting
            warnings.append(f"distortion with the '{s}' setting failed ({type(e).__name__}: {e})")
            continue
        why = plausible_distortion(dist, thermal)
        if why is None:
            if s != setting:
                dist["requested_setting"] = setting
                warnings.append(f"distortion: the '{setting}' setting gave no usable answer; the result is from '{s}'")
            return dist, warnings
        warnings.append(f"distortion with the '{s}' setting is not plausible ({why}) and was discarded")
    warnings.append("distortion not evaluated: no setting gave a usable answer")
    return None, warnings

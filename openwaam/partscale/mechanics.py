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
    """

    def __init__(self, material: Material, active, group, d, origin=(0, 0, 0),
                 inherent_strain=None):
        self.mat = material
        self.active = np.asarray(active, dtype=bool)
        self.group = np.asarray(group, dtype=int)
        self.d = np.asarray(d, dtype=float)
        self.origin = np.asarray(origin, dtype=float)
        if inherent_strain is None:
            e = -(1 - material.poisson) * material.yield_stress / material.youngs
            inherent_strain = (e, e, 0.0)
        self.eps0 = np.array(list(inherent_strain) + [0, 0, 0], dtype=float)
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
                     inherent_strain=None):
        """Build the mesh by coarsening a finished ThermalModel."""
        cx, cy, cz = coarsen
        act = thermal.t_act < 1e29
        nx, ny, nz = (np.array(act.shape) // np.array(coarsen)) * np.array(coarsen)
        # keep the top of the part: drop cells from the bottom of the substrate if needed
        z0 = act.shape[2] - nz
        a = act[:nx, :ny, z0:].reshape(nx // cx, cx, ny // cy, cy, nz // cz, cz)
        frac = a.mean(axis=(1, 3, 5))
        lay = thermal.layer_of[:nx, :ny, z0:].reshape(nx // cx, cx, ny // cy, cy, nz // cz, cz)
        lay = lay.max(axis=(1, 3, 5))
        active = frac >= 0.5
        group = np.where(lay >= 0, lay // layers_per_step, -1)
        origin = thermal.origin + np.array([0, 0, z0]) * thermal.d
        return cls(material or thermal.mat, active, group, thermal.d * np.array(coarsen),
                   origin, inherent_strain)

    # ---------------------------------------------------------------- solve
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

    def run(self, clamp="bottom", verbose=False) -> DistortionResult:
        """clamp: "bottom" fixes every node on the underside of the plate
        during the build; "corners" fixes only the four bottom corner regions."""
        ex, ey, ez = self.shape
        n = 3 * int(np.prod(self.nn))
        nid = np.arange(np.prod(self.nn)).reshape(self.nn)
        fixed = np.zeros(n, dtype=bool)
        if clamp == "bottom":
            bn = nid[:, :, 0].ravel()
        else:
            m = max(1, ex // 8), max(1, ey // 8)
            bn = np.concatenate([nid[:m[0] + 1, :m[1] + 1, 0].ravel(), nid[-m[0] - 1:, :m[1] + 1, 0].ravel(),
                                 nid[:m[0] + 1, -m[1] - 1:, 0].ravel(), nid[-m[0] - 1:, -m[1] - 1:, 0].ravel()])
        fixed[(3 * bn[:, None] + np.arange(3)).ravel()] = True

        u = np.zeros(n)
        Ue = np.zeros(self.shape + (24,))     # element nodal displacement since birth
        stress = np.zeros(self.shape + (6,))
        steps = sorted(g for g in np.unique(self.group[self.active]) if g >= 0)
        f0 = self.Fe @ self.eps0
        DB = self.D @ self.Bc
        for g in steps:
            mask = self.active & (self.group <= g)
            new = self.active & (self.group == g)
            K = self._assemble(mask)
            f = np.zeros(n)
            np.add.at(f, self.edof[new].ravel(), np.tile(f0, int(new.sum())))
            du = self._solve(K, f, fixed)
            u += du
            Ue[mask] += du[self.edof[mask]]
            stress[mask] += du[self.edof[mask]] @ DB.T
            stress[new] -= self.D @ self.eps0
            if verbose:
                print(f"  layer group {g}: {int(mask.sum())} elements, max |du| = {np.abs(du).max()*1e3:.3f} mm")
        u_clamped = u.copy()
        s_clamped = stress.copy()

        # release: remove the clamps, hold rigid-body motion with a 3-2-1 support
        mask = self.active
        K = self._assemble(mask)
        fint = np.zeros(n)
        born = mask & (self.group >= 0)
        fe = Ue[mask] @ self.Ke                       # Ke is symmetric
        fe -= np.where(born[mask][:, None], f0[None, :], 0.0)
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
        du = self._solve(K, -fint, fr)
        u_rel = u + du
        stress = stress.copy()
        stress[mask] += du[self.edof[mask]] @ DB.T
        U = u_rel.reshape(self.nn + (3,))
        Uc = u_clamped.reshape(self.nn + (3,))
        return DistortionResult(self.origin, self.d, self.shape, self.active, Uc, U,
                                s_clamped, stress, len(steps))

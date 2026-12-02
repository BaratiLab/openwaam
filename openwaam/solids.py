"""Any solid as a voxel grid, with a general layer planner and a printability check.

``VoxelSolid`` is what the generic image route produces (extrusion, solid of
revolution, visual hull) and what any mesh can be turned into. It follows the
same small protocol as ``parts.Impeller`` (``height``, ``layers``, ``feature``,
``printability``), so ``workflow.plan_build`` and everything after it work on it
unchanged.

The planner fills every slice with beads that follow its outline: closed
contours half a bead inside the boundary, then one step-over further in, and
so on to the middle. Whatever those contours leave uncovered (walls thinner
than a bead, the strip along the middle of a region) gets a single bead along
its skeleton.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


def _trace_skeleton(sk):
    """Polylines (lists of (i, j)) along a one-pixel-wide skeleton."""
    pts = set(map(tuple, np.argwhere(sk)))
    if not pts:
        return []
    nbrs = lambda p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                      if (a or b) and (p[0] + a, p[1] + b) in pts]
    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p in pts if deg[p] != 2}
    used, out = set(), []

    def walk(a, b):
        line = [a, b]
        used.add((a, b)); used.add((b, a))
        while line[-1] not in nodes:
            nxt = [q for q in nbrs(line[-1]) if q != line[-2] and (line[-1], q) not in used]
            if not nxt:
                break
            q = nxt[0]
            used.add((line[-1], q)); used.add((q, line[-1]))
            line.append(q)
            if q == line[0]:
                break
        return line

    for a in nodes:
        for b in nbrs(a):
            if (a, b) not in used:
                out.append(walk(a, b))
    seen = {p for l in out for p in l}
    for a in pts - seen:                       # closed rings without any node
        if a in seen:
            continue
        nb = nbrs(a)
        if nb:
            l = walk(a, nb[0])
            seen.update(l)
            out.append(l)
    return out


def _resample(line, ds):
    line = np.asarray(line, dtype=float)
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return line[:1]
    n = max(2, int(np.ceil(s[-1] / ds)) + 1)
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, line[:, 0]), np.interp(u, s, line[:, 1])]


def _smooth(line, k=5):
    line = np.asarray(line, dtype=float)
    if len(line) < k + 2:
        return line
    ker = np.ones(k) / k
    out = line.copy()
    for c in range(2):
        out[k // 2:-(k // 2), c] = np.convolve(line[:, c], ker, mode="valid")
    return out


@dataclass
class VoxelSolid:
    """occ[ix, iy, iz] is True where there is metal; iz = 0 sits on the build plate. h is the voxel edge, m."""
    occ: np.ndarray
    h: float
    name: str = "part"
    source: str = ""

    # ---------------------------------------------------------- basic facts
    @property
    def height(self):
        return self.occ.shape[2] * self.h

    @property
    def size(self):
        return tuple(n * self.h for n in self.occ.shape)

    def volume(self):
        v = float(self.occ.sum() * self.h ** 3)
        return dict(total=v)

    def trimmed(self):
        """Copy cropped to the occupied box, with one empty voxel around it in x and y."""
        idx = np.argwhere(self.occ)
        lo, hi = idx.min(0), idx.max(0) + 1
        o = self.occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        return replace(self, occ=np.pad(o, ((1, 1), (1, 1), (0, 0))))

    def _xy0(self):
        return -0.5 * self.occ.shape[0] * self.h, -0.5 * self.occ.shape[1] * self.h

    # --------------------------------------------------------- constructors
    @classmethod
    def extrude(cls, mask, pixel, height, h=None, name="extrusion"):
        """mask[ix, iy] (True = metal), pixel size in metres, extruded to `height`."""
        from scipy import ndimage as ndi
        h = h or pixel
        m = ndi.zoom(mask.astype(float), pixel / h, order=1) > 0.5 if abs(pixel / h - 1) > 1e-9 else mask.astype(bool)
        nz = max(1, int(round(height / h)))
        return cls(np.repeat(m[:, :, None], nz, axis=2), h, name, "extruded outline").trimmed()

    @classmethod
    def shell_of_revolution(cls, z, r_outer, wall, h=1.5e-3, name="shell"):
        """Thin-walled solid of revolution: the outer radius at heights z, and a wall thickness."""
        r_outer = np.asarray(r_outer, float)
        return cls.revolve(z, r_outer, np.clip(r_outer - wall, 0, None), h=h, name=name)

    @classmethod
    def revolve(cls, z, r_outer, r_inner=None, h=1.5e-3, name="revolved"):
        """Solid of revolution about z from the outer (and optionally inner) radius at heights z."""
        z, r_outer = np.asarray(z, float), np.asarray(r_outer, float)
        r_inner = np.zeros_like(z) if r_inner is None else np.broadcast_to(np.asarray(r_inner, float), z.shape)
        nz = max(1, int(round((z.max() - z.min()) / h)))
        zc = z.min() + (np.arange(nz) + 0.5) * h
        ro, ri = np.interp(zc, z, r_outer), np.interp(zc, z, r_inner)
        n = int(np.ceil(2 * ro.max() / h)) + 2
        c = (np.arange(n) + 0.5 - n / 2) * h
        R = np.hypot(*np.meshgrid(c, c, indexing="ij"))
        occ = (R[:, :, None] <= ro[None, None, :]) & (R[:, :, None] >= ri[None, None, :])
        return cls(occ, h, name, "revolved profile").trimmed()

    @classmethod
    def visual_hull(cls, front=None, side=None, top=None, h=1.5e-3, size=None, name="visual hull"):
        """Largest solid consistent with up to three orthographic silhouettes.

        front[ix, iz] looks along +y, side[iy, iz] along -x, top[ix, iy] straight
        down; all True = metal, any two are enough. `size` is the length of the
        part along x in metres (along y if there is no front or top view).
        """
        from scipy import ndimage as ndi
        if sum(v is not None for v in (front, side, top)) < 2:
            raise ValueError("a visual hull needs at least two views")
        def fit(m, shape):
            f = [s / n for s, n in zip(shape, m.shape)]
            return ndi.zoom(m.astype(float), f, order=1) > 0.5
        def crop(m):
            i = np.argwhere(m); return m[i[:, 0].min():i[:, 0].max() + 1, i[:, 1].min():i[:, 1].max() + 1]
        front, side, top = (None if v is None else crop(np.asarray(v, bool)) for v in (front, side, top))
        # pixel counts of the three extents, in the pixels of whichever view defines them
        if front is not None:
            px = size / front.shape[0]                  # metres per front pixel
            X, Z = front.shape[0] * px, front.shape[1] * px
            Y = (side.shape[0] * Z / side.shape[1]) if side is not None else top.shape[1] * X / top.shape[0]
        elif top is not None:
            px = size / top.shape[0]
            X, Y = top.shape[0] * px, top.shape[1] * px
            Z = side.shape[1] * Y / side.shape[0]
        else:
            raise ValueError("need a front or a top view")
        nx, ny, nz = (max(1, int(round(v / h))) for v in (X, Y, Z))
        occ = np.ones((nx, ny, nz), bool)
        if front is not None: occ &= fit(front, (nx, nz))[:, None, :]
        if side is not None: occ &= fit(side, (ny, nz))[None, :, :]
        if top is not None: occ &= fit(top, (nx, ny))[:, :, None]
        return cls(occ, h, name, "visual hull of %d views" % sum(v is not None for v in (front, side, top))).trimmed()

    @classmethod
    def frame(cls, size, tubes=(), bosses=(), plates=(), holes=(), h=1.5e-3, name="frame"):
        """A space frame drawn from primitives, in a box of `size` (x, y, z metres) standing on the build plate.

        tubes:  (points (N, 3), radius): a round bar along the polyline
        bosses: (x, y, z0, z1, radius): an upright cylinder
        plates: (three corner points, thickness): a flat triangular web
        holes:  (x, y, radius): a vertical through hole
        """
        n = [max(1, int(round(v / h))) for v in size]
        ax = [(np.arange(k) + 0.5) * h for k in n]
        occ = np.zeros(n, bool)

        def box(lo, hi):
            sl = tuple(slice(max(0, int(np.floor(l / h)) - 1), min(k, int(np.ceil(u / h)) + 1)) for l, u, k in zip(lo, hi, n))
            g = np.meshgrid(*(a[s_] for a, s_ in zip(ax, sl)), indexing="ij")
            return sl, np.stack(g, -1)

        for pts, r in tubes:
            pts = np.asarray(pts, float)
            for a, b in zip(pts[:-1], pts[1:]):
                sl, P = box(np.minimum(a, b) - r, np.maximum(a, b) + r)
                ab = b - a
                t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-18), 0, 1)
                occ[sl] |= np.linalg.norm(P - (a + t[..., None] * ab), axis=-1) <= r
        for x, y, z0, z1, r in bosses:
            sl, P = box((x - r, y - r, z0), (x + r, y + r, z1))
            occ[sl] |= (np.hypot(P[..., 0] - x, P[..., 1] - y) <= r) & (P[..., 2] >= z0) & (P[..., 2] <= z1)
        for tri, th in plates:
            a, b, c = (np.asarray(v, float) for v in tri)
            nrm = np.cross(b - a, c - a); nrm /= np.linalg.norm(nrm)
            sl, P = box(np.minimum(np.minimum(a, b), c) - th, np.maximum(np.maximum(a, b), c) + th)
            d = (P - a) @ nrm
            Q = P - d[..., None] * nrm
            inside = np.ones(d.shape, bool)
            for u, v in ((a, b), (b, c), (c, a)):
                inside &= np.cross(v - u, Q - u) @ nrm >= 0
            occ[sl] |= inside & (np.abs(d) <= 0.5 * th)
        for x, y, r in holes:
            sl, P = box((x - r, y - r, 0), (x + r, y + r, size[2]))
            occ[sl] &= ~(np.hypot(P[..., 0] - x, P[..., 1] - y) <= r)
        return cls(occ, h, name, "frame of tubes, bosses and webs").trimmed()

    @classmethod
    def from_stl(cls, path, h=1.5e-3, name=None):
        """Voxelise a closed triangle mesh (even-odd fill of every slice)."""
        from PIL import Image, ImageChops, ImageDraw
        from .robot.slicer import load_stl, slice_mesh
        tris = load_stl(path)
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        nx, ny, nz = (max(1, int(np.ceil(v / h))) for v in (hi - lo))
        occ = np.zeros((nx, ny, nz), bool)
        for k in range(nz):
            acc = Image.new("1", (nx, ny), 0)
            for loop in slice_mesh(tris, lo[2] + (k + 0.5) * h):
                one = Image.new("1", (nx, ny), 0)
                ImageDraw.Draw(one).polygon([((p[0] - lo[0]) / h, (p[1] - lo[1]) / h) for p in loop], fill=1)
                acc = ImageChops.logical_xor(acc, one)
            occ[:, :, k] = np.asarray(acc, bool).T
        return cls(occ, h, name or str(path), "mesh").trimmed()

    # --------------------------------------------------------- orientation
    def oriented(self, up):
        """Copy with the given axis pointing up: one of '+z', '-z', '+x', '-x', '+y', '-y'."""
        o = self.occ
        o = {"+z": o, "-z": o[:, ::-1, ::-1], "+x": np.transpose(o, (1, 2, 0)), "-x": np.transpose(o, (1, 2, 0))[:, ::-1, ::-1],
             "+y": np.transpose(o, (2, 0, 1)), "-y": np.transpose(o, (2, 0, 1))[:, ::-1, ::-1]}[up]
        return replace(self, occ=np.ascontiguousarray(o)).trimmed()

    def best_orientation(self, max_overhang_deg=30.0):
        """Try the six axis-aligned build directions; return (copy in the best one, its name, table of scores).
        The score is the unsupported share of the volume, then the height."""
        table = {}
        for up in ("+z", "-z", "+x", "-x", "+y", "-y"):
            s = self.oriented(up)
            a = s.analysis(max_overhang_deg=max_overhang_deg)
            table[up] = (a["unsupported_fraction"], s.height)
        best = min(table, key=lambda u: (round(table[u][0], 3), table[u][1]))
        return self.oriented(best), best, table

    # --------------------------------------------------------- printability
    def supported(self, max_overhang_deg=30.0):
        """(mask of metal that rests, layer by layer, on supported metal; number of voxels in islands that start in mid-air)."""
        from scipy import ndimage as ndi
        occ = self.occ
        t = np.tan(np.radians(max_overhang_deg))
        sup = np.zeros(occ.shape, bool)
        sup[:, :, 0] = occ[:, :, 0]
        float_ = 0
        for k in range(1, occ.shape[2]):
            cur = occ[:, :, k]
            if not cur.any():
                continue
            ok = np.zeros_like(cur)
            if sup[:, :, k - 1].any():
                ok = cur & (ndi.distance_transform_edt(~sup[:, :, k - 1]) <= 1.01)
                if k >= 2 and sup[:, :, k - 2].any():         # two layers back catches a sustained lean the raster hides
                    ok &= ndi.distance_transform_edt(~sup[:, :, k - 2]) <= 2 * t + 0.6
            sup[:, :, k] = ok
            lab, n = ndi.label(cur)
            if n:
                touch = np.asarray(ndi.maximum(occ[:, :, k - 1], lab, range(1, n + 1)))
                float_ += int(sum((lab == i + 1).sum() for i in np.nonzero(touch == 0)[0]))
        return sup, float_

    def analysis(self, bead_width=None, max_overhang_deg=30.0):
        """Numbers behind ``printability``: share of the volume no layer below supports
        within the overhang limit, share in islands that start in mid-air, and
        share in walls thinner than 0.7 bead widths."""
        from scipy import ndimage as ndi
        occ = self.occ
        sup, float_ = self.supported(max_overhang_deg)
        unsup = occ & ~sup
        tot = max(int(occ.sum()), 1)
        out = dict(unsupported_fraction=float(unsup.sum() / tot), floating_fraction=float(float_ / tot),
                   height=self.height, size=self.size, volume=float(tot * self.h ** 3))
        if bead_width:
            r = max(1.0, 0.35 * bead_width / self.h)
            n = int(np.ceil(r))
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            disk = (xx ** 2 + yy ** 2) <= r * r
            thin = 0
            for k in range(occ.shape[2]):
                m = occ[:, :, k]
                if m.any():
                    thin += int((m & ~ndi.binary_opening(m, structure=disk)).sum())
            out["thin_fraction"] = float(thin / tot)
            out["beads_across"] = float(min(self.size[0], self.size[1]) / bead_width)
        return out

    def printability(self, bead_width, max_overhang_deg=30.0):
        a = self.analysis(bead_width, max_overhang_deg)
        w = []
        if a["floating_fraction"] > 0.002:
            w.append(f"{100 * a['floating_fraction']:.1f} % of the volume starts in mid-air: it needs support or another build direction")
        if a["unsupported_fraction"] > 0.02:
            w.append(f"{100 * a['unsupported_fraction']:.1f} % of the volume overhangs by more than {max_overhang_deg:.0f} degrees")
        if a.get("thin_fraction", 0) > 0.05:
            w.append(f"{100 * a['thin_fraction']:.1f} % of the volume is in features thinner than 0.7 bead widths: they will come out one bead thick")
        if a.get("beads_across", 9) < 2:
            w.append("the part is less than two beads across")
        return w

    # --------------------------------------------------------------- layers
    @staticmethod
    def feature(k, loop):
        loop = np.asarray(loop)
        return "solid" if np.allclose(loop[0], loop[-1], atol=1e-9) else "wall"

    def _slice(self, z, pixel):
        from scipy import ndimage as ndi
        k = int(np.clip(z / self.h, 0, self.occ.shape[2] - 1))
        m = self.occ[:, :, k]
        f = self.h / pixel
        if f > 1.01:
            m = ndi.zoom(ndi.gaussian_filter(m.astype(float), 0.6), f, order=1) > 0.5
        return np.pad(m, 2), self.h / max(f, 1.0) if f > 1.01 else self.h

    def layers(self, layer_height, step_over, ds=2.5e-3, pixel=0.5e-3, return_masks=False):
        """Planar slices as bead centrelines for ``Toolpath.from_contours``."""
        import contourpy
        from PIL import Image, ImageDraw
        from scipy import ndimage as ndi
        from skimage.morphology import skeletonize
        n_layers = max(1, int(round(self.height / layer_height)))
        x0, y0 = self._xy0()
        out, masks = [], []
        for k in range(n_layers):
            m, p = self._slice((k + 0.5) * self.height / n_layers, pixel)
            to_xy = lambda q: np.c_[x0 + (q[:, 0] - 2 + 0.5) * p, y0 + (q[:, 1] - 2 + 0.5) * p]
            loops = []
            if m.any():
                dist = ndi.distance_transform_edt(m) * p
                lev, levels = 0.5 * step_over, []
                while dist.max() >= lev:
                    levels.append(lev); lev += step_over
                rings = []
                for li, lv in enumerate(levels if k % 2 == 0 else levels[::-1]):
                    # a ring only where there is room for it: a strip barely wider than a bead would
                    # otherwise get two rings a hair apart. Such strips are left to the skeleton pass.
                    core = dist >= lv + 0.3 * step_over
                    if not core.any():
                        continue
                    room = (dist >= lv) & (ndi.distance_transform_edt(~core) * p <= 0.3 * step_over + 1.5 * p)
                    gen = contourpy.contour_generator(z=np.where(room, dist, np.minimum(dist, lv - 0.5 * p)).T)
                    for c in gen.lines(lv):
                        if len(c) >= 4 and np.linalg.norm(c.max(0) - c.min(0)) * p > 0.6 * step_over:
                            rings.append(c if (k + li) % 2 == 0 else c[::-1])
                # what the rings do not cover gets one bead along its skeleton
                img = Image.new("1", m.shape, 0)
                dr = ImageDraw.Draw(img)
                for c in rings:
                    dr.line([tuple(v) for v in c], fill=1, width=1)
                covered = np.asarray(img, bool).T
                d2 = ndi.distance_transform_edt(~covered) * p if covered.any() else np.full(m.shape, np.inf)
                un = m & (d2 > 0.70 * step_over)
                walls = []
                if un.any():
                    lab, n = ndi.label(un)
                    area = ndi.sum(un, lab, range(1, n + 1)) * p * p
                    keep = np.isin(lab, 1 + np.nonzero(area > 0.15 * step_over ** 2)[0])
                    if keep.any():
                        for line in _trace_skeleton(skeletonize(keep)):
                            line = _smooth(np.asarray(line, float), 7)
                            if len(line) >= 2 and np.linalg.norm(np.diff(line, axis=0), axis=1).sum() * p > 0.8 * step_over:
                                walls.append(line)
                for c in rings:
                    c = _resample(to_xy(c), ds)
                    c[-1] = c[0]
                    loops.append(c)
                for n_, c in enumerate(walls):
                    c = _resample(to_xy(c), ds)
                    if np.allclose(c[0], c[-1], atol=1e-9):          # a ring-shaped wall: open it by one sample
                        c = c[:-1]
                    loops.append(c[::-1] if (k + n_) % 2 else c)
            out.append(loops)
            masks.append((m, p))
        return (out, masks) if return_masks else out

    def coverage(self, layer_height, step_over, pixel=0.5e-3):
        """How well the planned beads fill the slices: share of the part within
        0.6 step-overs of a bead centreline, and bead area laid outside the part
        relative to the part."""
        from PIL import Image, ImageDraw
        from scipy import ndimage as ndi
        layers, masks = self.layers(layer_height, step_over, pixel=pixel, return_masks=True)
        x0, y0 = self._xy0()
        inside = total = outside = 0
        for loops, (m, p) in zip(layers, masks):
            if not m.any():
                continue
            img = Image.new("1", m.shape, 0); dr = ImageDraw.Draw(img)
            for c in loops:
                q = np.c_[(c[:, 0] - x0) / p + 1.5, (c[:, 1] - y0) / p + 1.5]
                dr.line([tuple(v) for v in q], fill=1, width=1)
            path = np.asarray(img, bool).T
            near = (ndi.distance_transform_edt(~path) * p <= 0.6 * step_over) if path.any() else np.zeros(m.shape, bool)
            inside += int((m & near).sum()); total += int(m.sum()); outside += int((near & ~m).sum())
        return dict(covered=inside / max(total, 1), outside=outside / max(total, 1))

    # ----------------------------------------------------------------- mesh
    def mesh(self):
        from scipy import ndimage as ndi
        from skimage.measure import marching_cubes
        f = np.pad(self.occ.astype(float), 2)
        v, faces, _, _ = marching_cubes(ndi.gaussian_filter(f, 0.7), 0.5)
        x0, y0 = self._xy0()
        v = (v - 2 + 0.5) * self.h + np.array([x0, y0, 0.0])
        return v[faces[:, ::-1]]

    def save_stl(self, path):
        from .robot.slicer import save_stl
        tris = self.mesh()
        save_stl(path, tris)
        return tris

    def iou(self, other):
        """Overlap with another solid of the same voxel size, both centred in x, y and sitting on the plate."""
        a, b = self.occ, other.occ
        n = [max(s, t) for s, t in zip(a.shape, b.shape)]
        def put(o):
            g = np.zeros(n, bool)
            i, j = (n[0] - o.shape[0]) // 2, (n[1] - o.shape[1]) // 2
            g[i:i + o.shape[0], j:j + o.shape[1], :o.shape[2]] = o
            return g
        A, B = put(a), put(b)
        return float((A & B).sum() / max((A | B).sum(), 1))

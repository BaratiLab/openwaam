"""Parametric parts that come with their own deposition strategy.

``Impeller`` is a centrifugal compressor wheel: a hub of revolution on a back
plate, a bore, and backswept blades (full blades plus splitters). It can
write itself as an STL mesh and slice itself into planar layers for
``Toolpath.from_contours``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Impeller:
    """Centrifugal impeller, axis along +z, back plate on the build plate. SI units.

    Meridional shape
        hub:    r_hub(z) = r_nose + (radius - r_nose) * (1 - (z - plate) / hub_height) ** hub_exponent
                above the back plate, a cylinder of r_nose above that.
        shroud: blades are cut at blade_top inside r_inducer and follow a
                quarter ellipse down to plate + tip_width at the rim.
    Blades
        Camber line in plan view is a logarithmic spiral with angle
        `backsweep` to the radius; `lean` (rad/m) rotates it with height,
        which bends the inducer forward. Lean makes the blade overhang by
        atan(r * lean) from vertical.
    """
    radius: float = 0.100
    height: float = 0.072
    r_nose: float = 0.022
    r_bore: float = 0.010
    plate: float = 0.004               # back-plate thickness
    hub_height: float = 0.058          # height of the curved part of the hub above the plate
    hub_exponent: float = 2.5
    blade_top: float = 0.060           # z of the blade leading edges
    r_inducer: float = 0.060           # blade tip radius at the inlet
    tip_width: float = 0.010           # blade height at the rim (exit width b2)
    n_blades: int = 8
    n_splitters: int = 8
    r_splitter: float = 0.052          # splitters start at this radius
    backsweep: float = np.deg2rad(42.0)
    lean: float = 4.0                  # rad/m
    blade_thickness: float = 0.0057

    # ------------------------------------------------------------ meridional
    def r_hub(self, z):
        z = np.asarray(z, dtype=float)
        s = np.clip(1.0 - (z - self.plate) / self.hub_height, 0.0, 1.0)
        return np.where(z < self.plate, self.radius,
                        self.r_nose + (self.radius - self.r_nose) * s ** self.hub_exponent)

    def z_hub(self, r):
        r = np.asarray(r, dtype=float)
        s = np.clip((r - self.r_nose) / (self.radius - self.r_nose), 0.0, 1.0)
        return self.plate + self.hub_height * (1.0 - s ** (1.0 / self.hub_exponent))

    def z_shroud(self, r):
        r = np.asarray(r, dtype=float)
        zt = self.plate + self.tip_width
        u = np.clip((self.radius - r) / (self.radius - self.r_inducer), 0.0, 1.0)
        return np.where(r <= self.r_inducer, self.blade_top,
                        self.blade_top - (self.blade_top - zt) * np.sqrt(1.0 - u ** 2))

    def r_shroud(self, z):
        z = np.asarray(z, dtype=float)
        zt = self.plate + self.tip_width
        u = np.clip((self.blade_top - z) / (self.blade_top - zt), 0.0, 1.0)
        return self.radius - (self.radius - self.r_inducer) * np.sqrt(1.0 - u ** 2)

    def theta(self, r, z):
        """Angle of the blade camber surface at radius r and height z (blade 0)."""
        return -np.tan(self.backsweep) * np.log(np.asarray(r) / self.r_nose) + self.lean * np.asarray(z)

    def blade_starts(self):
        """(start angle, inner radius) of every blade."""
        out = [(2 * np.pi * i / self.n_blades, self.r_nose) for i in range(self.n_blades)]
        if self.n_splitters:
            off = np.pi / self.n_blades
            out += [(off + 2 * np.pi * i / self.n_splitters, self.r_splitter) for i in range(self.n_splitters)]
        return out

    def scaled(self, diameter, **changes):
        """Geometrically similar wheel of another diameter (lean scales inversely), with optional overrides."""
        from dataclasses import replace
        f = diameter / (2.0 * self.radius)
        lengths = ("radius", "height", "r_nose", "r_bore", "plate", "hub_height", "blade_top", "r_inducer",
                   "tip_width", "r_splitter", "blade_thickness")
        kw = {k: getattr(self, k) * f for k in lengths}
        kw["lean"] = self.lean / f
        kw.update(changes)
        return replace(self, **kw)

    def printability(self, bead_width):
        """Warnings about features a bead of this width cannot make."""
        out = []
        n = self.n_blades + self.n_splitters
        pitch = 2 * np.pi * self.r_splitter / max(n, 1)
        if pitch < 1.8 * bead_width:
            out.append(f"blade pitch at the splitter radius is {pitch * 1e3:.1f} mm, less than 1.8 bead widths: "
                       f"neighbouring blades will merge")
        if 2 * np.pi * self.r_nose / max(self.n_blades, 1) < 1.3 * bead_width:
            out.append("full blades merge at the hub nose")
        if self.r_nose - self.r_bore < bead_width:
            out.append("the nose wall is thinner than one bead")
        if np.degrees(self.max_overhang()) > 30:
            out.append(f"blade lean reaches {np.degrees(self.max_overhang()):.0f} degrees from vertical")
        return out

    def fit_to_bead(self, layer_height, step_over):
        """Copy whose height is a whole number of layers and whose blades are one bead thick."""
        from dataclasses import replace
        return replace(self, height=round(self.height / layer_height) * layer_height, blade_thickness=step_over)

    @staticmethod
    def feature(k, loop):
        """Name of the feature a polyline of ``layers()`` belongs to: closed rings are hub, open lines are blades."""
        loop = np.asarray(loop)
        return "hub" if np.allclose(loop[0], loop[-1], atol=1e-9) else "blade"

    def max_overhang(self):
        """Largest blade lean from vertical, rad."""
        return float(np.arctan(self.radius * abs(self.lean)))

    def volume(self, n=4000):
        z = (np.arange(n) + 0.5) * self.height / n
        hub = np.pi * (self.r_hub(z) ** 2 - self.r_bore ** 2).sum() * self.height / n
        blades = 0.0
        cosb = np.cos(self.backsweep)
        for _, r0 in self.blade_starts():
            r = np.linspace(r0, self.radius, 400)
            hgt = np.clip(self.z_shroud(r) - self.z_hub(r), 0, None)
            blades += np.trapezoid(hgt, r) / cosb * self.blade_thickness
        return dict(hub=float(hub), blades=float(blades), total=float(hub + blades))

    # ---------------------------------------------------------------- layers
    def layers(self, layer_height, step_over, ds=2.5e-3, overlap=0.5):
        """Planar slices as bead centrelines, for ``Toolpath.from_contours``.

        Every layer is: concentric rings filling the hub annulus (direction
        of fill alternates between layers, ring start points are staggered),
        then one bead per blade from the hub outwards (direction alternates).
        `overlap` is how far, in bead widths, a blade bead starts inside the hub.
        """
        n_layers = int(round(self.height / layer_height))
        w = self.blade_thickness
        out = []
        for k in range(n_layers):
            z = (k + 0.5) * layer_height
            loops = []
            ro = float(self.r_hub(z)) - 0.5 * step_over
            ri = self.r_bore + 0.5 * step_over
            n_r = max(1, int(np.ceil((ro - ri) / step_over - 1e-9)) + 1)      # ring spacing never above the step-over
            radii = np.linspace(ro, ri, n_r) if n_r > 1 else np.array([0.5 * (ro + ri)])
            if k % 2:
                radii = radii[::-1]
            for m, r in enumerate(radii):
                n = max(16, int(np.ceil(2 * np.pi * r / ds)))
                th = 2.399963 * (k + 0.37 * m) + np.linspace(0, 2 * np.pi, n + 1) * (1 if (k + m) % 2 == 0 else -1)
                loops.append(np.c_[r * np.cos(th), r * np.sin(th)])
            if self.plate <= z <= self.blade_top:
                rs = float(self.r_shroud(z))
                rh = float(self.r_hub(z))
                for b, (th0, r0) in enumerate(self.blade_starts()):
                    a = max(rh - overlap * w, r0)
                    if rs - a < 1.5 * w:
                        continue
                    r = np.linspace(a, rs, max(2, int(np.ceil((rs - a) / np.cos(self.backsweep) / ds)) + 1))
                    th = th0 + self.theta(r, z)
                    line = np.c_[r * np.cos(th), r * np.sin(th)]
                    loops.append(line[::-1] if (k + b) % 2 else line)
            out.append(loops)
        return out

    # ------------------------------------------------------------------ mesh
    def mesh(self, n_theta=144, n_z=80, n_r=60, n_h=14):
        """Triangles (N, 3, 3). The hub is one closed solid; every blade is a
        closed solid that starts slightly inside the hub."""
        tris = []

        def quads(P):                      # P[i, j] grid of points -> triangles
            a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
            t = np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)])
            tris.append(t.reshape(-1, 3, 3))

        th = np.linspace(0, 2 * np.pi, n_theta + 1)
        zc = self.plate + self.hub_height
        z = np.r_[0.0, np.linspace(self.plate, zc, n_z), self.height]
        r = self.r_hub(np.r_[0.0, z[1:-1] - 1e-12, zc])
        r[-1] = self.r_nose
        prof = np.c_[np.r_[self.r_bore, r, self.r_bore, self.r_bore], np.r_[0.0, z, self.height, 0.0]]
        P = np.stack([prof[:, 0, None] * np.cos(th), prof[:, 0, None] * np.sin(th),
                      np.broadcast_to(prof[:, 1, None], (len(prof), len(th)))], -1)
        quads(P[:, ::-1])
        hw = 0.5 * self.blade_thickness
        for th0, r0 in self.blade_starts():
            rr = np.linspace(r0, self.radius, n_r)
            zl = np.maximum(self.z_hub(rr) - 0.002, 0.0)
            zu = np.maximum(self.z_shroud(rr), zl + 1e-4)
            s = np.linspace(0, 1, n_h)
            R = np.broadcast_to(rr[:, None], (n_r, n_h))
            Z = zl[:, None] + (zu - zl)[:, None] * s
            sides = []
            for sg in (+1, -1):
                T = th0 + self.theta(R, Z) + sg * hw / np.cos(self.backsweep) / R
                sides.append(np.stack([R * np.cos(T), R * np.sin(T), Z], -1))
            A, B = sides
            quads(A)
            quads(B[::-1])
            for ea, eb in ((A[0], B[0]), (B[-1], A[-1]), (B[:, 0], A[:, 0]), (A[:, -1], B[:, -1])):
                quads(np.stack([ea, eb], 0))
        return np.concatenate(tris)

    def save_stl(self, path, **kw):
        from .robot.slicer import save_stl
        tris = self.mesh(**kw)
        save_stl(path, tris)
        return tris

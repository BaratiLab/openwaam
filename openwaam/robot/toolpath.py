"""Deposition toolpaths in part coordinates (metres, z up, build plate at z = 0)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bead import BeadModel


@dataclass
class Segment:
    p0: np.ndarray
    p1: np.ndarray
    arc_on: bool
    speed: float
    layer: int = 0
    power: float = 1.0      # arc power multiplier for this segment

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))


@dataclass
class Dwell:
    duration: float
    layer: int = 0


@dataclass
class Toolpath:
    """Ordered list of Segment and Dwell items.

    Arc-on segments give the TCP (wire tip) position at the *top* of the bead
    being laid, so a bead of layer k spans z in [p.z - layer_height, p.z].
    """
    items: list = field(default_factory=list)
    bead_width: float = 6e-3
    layer_height: float = 2e-3
    travel_speed: float = 8e-3
    rapid_speed: float = 0.1
    clearance: float = 0.02

    # ------------------------------------------------------------ building
    def _last(self):
        for it in reversed(self.items):
            if isinstance(it, Segment):
                return it.p1
        return None

    def travel_to(self, p, layer=0):
        """Arc-off move: lift, traverse, lower."""
        p = np.asarray(p, dtype=float)
        last = self._last()
        if last is None:
            self.items.append(Segment(p + [0, 0, self.clearance], p, False, self.rapid_speed, layer))
            return self
        if np.allclose(last, p):
            return self
        zc = max(last[2], p[2]) + self.clearance
        a = np.array([last[0], last[1], zc])
        b = np.array([p[0], p[1], zc])
        for q0, q1 in ((last, a), (a, b), (b, p)):
            if np.linalg.norm(q1 - q0) > 1e-9:
                self.items.append(Segment(q0.copy(), q1.copy(), False, self.rapid_speed, layer))
        return self

    def weld(self, points, layer=0, speed=None, power=1.0):
        """Arc-on polyline. Travels to the first point if needed. `power`
        scales the arc power on this polyline (heat input tuning per feature)."""
        pts = [np.asarray(p, dtype=float) for p in points]
        self.travel_to(pts[0], layer)
        for a, b in zip(pts[:-1], pts[1:]):
            if np.linalg.norm(b - a) > 1e-9:
                self.items.append(Segment(a, b, True, speed or self.travel_speed, layer, power))
        return self

    def dwell(self, duration, layer=0):
        if duration > 0:
            self.items.append(Dwell(float(duration), layer))
        return self

    def retract(self):
        last = self._last()
        if last is not None:
            self.items.append(Segment(last.copy(), last + [0, 0, self.clearance], False,
                                      self.rapid_speed, self.n_layers - 1))
        return self

    # ------------------------------------------------------------- queries
    @property
    def segments(self):
        return [it for it in self.items if isinstance(it, Segment)]

    @property
    def welds(self):
        return [s for s in self.segments if s.arc_on]

    @property
    def n_layers(self):
        return 1 + max((it.layer for it in self.items), default=0)

    @property
    def weld_length(self):
        return sum(s.length for s in self.welds)

    @property
    def arc_time(self):
        return sum(s.length / s.speed for s in self.welds)

    @property
    def nominal_time(self):
        t = sum(s.length / s.speed for s in self.segments)
        return t + sum(it.duration for it in self.items if isinstance(it, Dwell))

    def bounds(self, welds_only=True):
        segs = self.welds if welds_only else self.segments
        pts = np.array([p for s in segs for p in (s.p0, s.p1)])
        return pts.min(axis=0), pts.max(axis=0)

    def deposited_volume(self, bead_area):
        return self.weld_length * bead_area

    def summary(self):
        lo, hi = self.bounds()
        return dict(layers=self.n_layers, weld_length=self.weld_length, arc_time=self.arc_time,
                    nominal_time=self.nominal_time, size=(hi - lo).tolist(),
                    bead_width=self.bead_width, layer_height=self.layer_height)

    # ---------------------------------------------------------- generators
    @classmethod
    def _new(cls, bead: BeadModel | None, layer_height, travel_speed, bead_width=None, **kw):
        bw = bead_width or (bead.width if bead else 6e-3)
        return cls(bead_width=bw, layer_height=layer_height, travel_speed=travel_speed, **kw)

    @classmethod
    def wall(cls, length, n_layers, layer_height, travel_speed, bead: BeadModel | None = None,
             origin=(0.0, 0.0, 0.0), alternate=True, interpass_dwell=0.0, **kw):
        """Single-bead wall along +x. alternate=True reverses every layer,
        which evens out the start/end height error."""
        tp = cls._new(bead, layer_height, travel_speed, **kw)
        o = np.asarray(origin, dtype=float)
        for k in range(n_layers):
            z = o[2] + (k + 1) * layer_height
            a = np.array([o[0], o[1], z])
            b = np.array([o[0] + length, o[1], z])
            if alternate and k % 2:
                a, b = b, a
            tp.weld([a, b], layer=k)
            if k < n_layers - 1:
                tp.dwell(interpass_dwell, layer=k)
        return tp.retract()

    @classmethod
    def cylinder(cls, radius, n_layers, layer_height, travel_speed, bead: BeadModel | None = None,
                 center=(0.0, 0.0, 0.0), n_seg=72, interpass_dwell=0.0, stagger=True, **kw):
        """Thin-walled cylinder. stagger rotates the start point every layer
        so the start/stop defects do not stack."""
        tp = cls._new(bead, layer_height, travel_speed, **kw)
        c = np.asarray(center, dtype=float)
        for k in range(n_layers):
            z = c[2] + (k + 1) * layer_height
            th0 = (k * 2.0 * np.pi * 0.382) if stagger else 0.0
            th = th0 + np.linspace(0, 2 * np.pi, n_seg + 1)
            pts = np.c_[c[0] + radius * np.cos(th), c[1] + radius * np.sin(th), np.full(th.shape, z)]
            tp.weld(list(pts), layer=k)
            if k < n_layers - 1:
                tp.dwell(interpass_dwell, layer=k)
        return tp.retract()

    @classmethod
    def block(cls, lx, ly, n_layers, travel_speed, bead: BeadModel, origin=(0.0, 0.0, 0.0),
              interpass_dwell=0.0, rotate_layers=True, layer_height=None, **kw):
        """Solid block filled with a zigzag raster at the bead step-over,
        raster direction rotated 90 degrees every layer."""
        lh = layer_height or bead.layer_height_multibead
        tp = cls._new(bead, lh, travel_speed, **kw)
        o = np.asarray(origin, dtype=float)
        step = bead.step_over
        w = bead.width
        for k in range(n_layers):
            z = o[2] + (k + 1) * lh
            along_x = not (rotate_layers and k % 2)
            L, W = (lx, ly) if along_x else (ly, lx)
            n = max(1, int(np.floor((W - w) / step + 1e-9)) + 1)
            offs = (W - (n - 1) * step) / 2.0 + step * np.arange(n)
            pts = []
            for m, c in enumerate(offs):
                a, b = w / 2.0, L - w / 2.0
                if m % 2:
                    a, b = b, a
                pts += [(a, c), (b, c)]
            pts = np.array(pts)
            if not along_x:
                pts = pts[:, ::-1]
            tp.weld([np.array([o[0] + p[0], o[1] + p[1], z]) for p in pts], layer=k)
            if k < n_layers - 1:
                tp.dwell(interpass_dwell, layer=k)
        return tp.retract()

    @classmethod
    def from_contours(cls, layers, layer_height, travel_speed, bead: BeadModel | None = None,
                      interpass_dwell=0.0, z0=0.0, power=None, **kw):
        """layers: list (per layer) of lists of (N, 2) closed or open polylines.
        power: optional function (layer index, polyline) -> arc power multiplier."""
        tp = cls._new(bead, layer_height, travel_speed, **kw)
        for k, loops in enumerate(layers):
            z = z0 + (k + 1) * layer_height
            for loop in loops:
                loop = np.asarray(loop, dtype=float)
                tp.weld([np.array([p[0], p[1], z]) for p in loop], layer=k,
                        power=1.0 if power is None else float(power(k, loop)))
            if k < len(layers) - 1:
                tp.dwell(interpass_dwell, layer=k)
        return tp.retract()

    @classmethod
    def from_stl(cls, path, layer_height, travel_speed, bead: BeadModel | None = None,
                 interpass_dwell=0.0, **kw):
        """Thin-walled part: one bead following the outline of every slice.
        The outline is treated as the bead centreline."""
        from .slicer import load_stl, slice_mesh
        tris = load_stl(path)
        zmin, zmax = tris[:, :, 2].min(), tris[:, :, 2].max()
        n = max(1, int(round((zmax - zmin) / layer_height)))
        layers = []
        for k in range(n):
            layers.append(slice_mesh(tris, zmin + (k + 0.5) * layer_height))
        return cls.from_contours(layers, layer_height, travel_speed, bead, interpass_dwell,
                                 z0=0.0, **kw)
